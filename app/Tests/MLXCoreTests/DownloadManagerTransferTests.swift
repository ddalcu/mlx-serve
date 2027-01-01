import Combine
import AppKit
import Network
import XCTest
@testable import MLXCore

/// Collects published progress values from a Combine sink.
private final class ProgressSamples: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Double] = []
    func append(_ v: Double) { lock.withLock { storage.append(v) } }
    var values: [Double] { lock.withLock { storage } }
}

/// Drives the REAL `DownloadManager.download(repoId:)` loop — tree listing,
/// per-file retry, resume, commit, cancel — against a stub Hugging Face origin.
///
/// `ChunkedDownloadTests` proves the transport assembles bytes correctly; this
/// proves the loop AROUND it still behaves once files arrive over N connections
/// instead of one. Those are different bugs: a transport that works and a
/// commit path that leaves a `.partial` behind both "download fine".
@MainActor
final class DownloadManagerTransferTests: XCTestCase {
    private var tempRoot: String!
    private var savedSession: URLSession!

    private let repoId = "acme/fixture-model"

    override func setUpWithError() throws {
        tempRoot = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("mlx-serve-dm-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: tempRoot, withIntermediateDirectories: true)
        savedSession = DownloadSession.shared
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HuggingFaceStubProtocol.self]
        config.httpMaximumConnectionsPerHost = 20
        DownloadSession.shared = URLSession(configuration: config)
        HuggingFaceStubProtocol.reset()
    }

    override func tearDownWithError() throws {
        DownloadSession.shared.invalidateAndCancel()
        DownloadSession.shared = savedSession
        HuggingFaceStubProtocol.reset()
        try? FileManager.default.removeItem(atPath: tempRoot)
    }

    // MARK: - Happy path

    func testAWholeRepoLandsIntactWithNoLeftovers() async throws {
        let files = Self.fixtureFiles()
        HuggingFaceStubProtocol.serve(repo: repoId, files: files)
        let manager = DownloadManager(modelsRoot: tempRoot)

        await manager.download(repoId: repoId)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed,
                       "error: \(manager.downloads[repoId]?.error ?? "-")")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        for (name, body) in files {
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name))),
                           body, "\(name) did not reassemble")
        }
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
        XCTAssertTrue(manager.isReady(repoId))
    }

    func testTheProgressBarOnlyEverMovesForward() async throws {
        // Every bar in the app used to render the CURRENT FILE's fraction, so a
        // repo of N files ran 0→100% N times and people read the resets as a
        // download that kept restarting. `progress` is the whole transfer, and
        // the fixture is the shape that exposes the difference: two tiny files
        // and then a 40 MB one, so per-file progress fills the bar twice before
        // the real work starts.
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles())
        let manager = DownloadManager(modelsRoot: tempRoot)

        let samples = ProgressSamples()
        let repo = repoId
        let sub = manager.$downloads.sink { d in
            if let p = d[repo]?.progress { samples.append(p) }
        }
        defer { sub.cancel() }

        await manager.download(repoId: repoId)
        XCTAssertEqual(manager.downloads[repoId]?.status, .completed)

        let values = samples.values
        XCTAssertGreaterThan(values.count, 3, "no progress was published")
        XCTAssertEqual(values, values.sorted(),
                       "progress went backwards — the bar resets: \(values)")
        // The two small files are ~40 bytes of a 40 MB transfer. Finishing them
        // must barely move the bar; a per-file fraction would report 100%.
        let firstMove = try XCTUnwrap(values.first { $0 > 0 })
        XCTAssertLessThan(firstMove, 0.01,
                          "finishing the first small file filled the bar (\(firstMove))")
        XCTAssertEqual(values.last, 1.0)
    }

    func testTheBigFileActuallyUsedManyConnections() async throws {
        // Guard against the feature silently becoming a no-op: the plan is
        // derived from the tree listing's size, and a listing that reports 0
        // would quietly single-stream everything.
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles())
        await DownloadManager(modelsRoot: tempRoot).download(repoId: repoId)

        let shardRequests = HuggingFaceStubProtocol.requests
            .filter { $0.path.hasSuffix("model.safetensors") }
        XCTAssertGreaterThan(shardRequests.count, 1, "the shard was fetched as a single stream")
        XCTAssertTrue(shardRequests.allSatisfy { $0.range != nil })
    }

    // MARK: - Failure and resume

    func testATransientFailureIsRetriedAndTheFileStillLands() async throws {
        let files = Self.fixtureFiles()
        // Every chunk of the shard dies once, then the origin behaves.
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, failFirstNShardChunks: 4)
        let manager = DownloadManager(modelsRoot: tempRoot, retryBaseDelay: 0.005)

        await manager.download(repoId: repoId)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed,
                       "error: \(manager.downloads[repoId]?.error ?? "-")")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors"))),
                       files.first { $0.0 == "model.safetensors" }!.1)
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
    }

    func testASecondRunSkipsWhatIsAlreadyOnDisk() async throws {
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles())
        let manager = DownloadManager(modelsRoot: tempRoot)
        await manager.download(repoId: repoId)

        HuggingFaceStubProtocol.clearRequests()
        await manager.download(repoId: repoId)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed)
        let fileFetches = HuggingFaceStubProtocol.requests.filter { !$0.path.contains("/api/") }
        XCTAssertTrue(fileFetches.isEmpty, "re-fetched: \(fileFetches.map(\.path))")
    }

    // MARK: - Cancel

    func testCancelDuringATransferLeavesNoFootprint() async throws {
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles(), throttle: true) {
            firstChunk.fulfill()
        }
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "download settled")
        manager.start(repoId: repoId) { finished.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancel(repoId)
        await fulfillment(of: [finished], timeout: 30)

        XCTAssertNil(manager.downloads[repoId], "a cancelled download must not leave a row")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir), "cancel must leave zero footprint")
    }

    /// A bundle's dependency can be a chat model installed long before (LTX's Gemma 3 12B).
    func testCancellingABundleKeepsTheComponentAlreadyInstalled() async throws {
        let installed = "acme/text-encoder"
        let files = Self.fixtureFiles()
        let installedDir = try writeModel(installed, files)
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, throttle: true) {
            firstChunk.fulfill()
        }
        let bundle = Self.bundle([repoId, installed])
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "bundle settled")
        manager.startBundle(bundle) { finished.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancelBundle(bundle)
        await fulfillment(of: [finished], timeout: 30)

        for (name, body) in files {
            XCTAssertEqual(try? Data(contentsOf: URL(fileURLWithPath: (installedDir as NSString).appendingPathComponent(name))),
                           body, "\(name) of the installed model")
        }
        XCTAssertNil(manager.downloads[repoId])
        XCTAssertFalse(FileManager.default.fileExists(atPath: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)),
                       "what the bundle was fetching leaves nothing")
    }

    /// A folder that held files before the bundle ran (a pack short of a newer file) keeps them,
    /// also when the cancel comes from the repo's own row in the Downloads tab.
    func testCancellingAPausedBundleKeepsWhatTheFolderAlreadyHeld() async throws {
        let dir = try writeModel(repoId, [("older.safetensors", Data("weights".utf8))])
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles(), throttle: true)
        let bundle = Self.bundle([repoId], marker: "newer.json")
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.startBundle(bundle) { paused.fulfill() }
        try await waitForPartial(under: dir)
        manager.pauseBundle(bundle)
        await fulfillment(of: [paused], timeout: 30)

        manager.cancel(repoId)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertTrue(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent("older.safetensors")))
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
    }

    private func writeModel(_ repo: String, _ files: [(String, Data)]) throws -> String {
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repo)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        for (name, body) in files {
            try body.write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
        return dir
    }

    private static func bundle(_ repos: [String], marker: String = "config.json") -> MediaBundle {
        MediaBundle(id: "test:\(repos[0])", displayName: "test",
                    components: repos.map { MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: [marker]) },
                    sizeEstimateGB: 0)
    }

    /// The GGUF twin of the test above, and NOT covered by it: a quant download
    /// unwinds through `finalizeIfCancelledGguf` → `removeGgufQuant`, a
    /// completely different cleanup path from the whole-repo `wipeDownloadDir`.
    /// A quant that never committed exists ONLY as `<name>.gguf.partial`, so a
    /// cleanup keyed on the committed name deletes nothing — and on the repo
    /// this came from that is tens of GB of an 86 GB file left behind by a
    /// Cancel that reported success, with no UI able to reach it (the Delete
    /// submenu lists COMPLETE quants only).
    func testCancellingAGgufQuantLeavesNoPartialBehind() async throws {
        let gguf = "DeepSeek-V4-Flash-IQ2XXS-w2Q2K-chat-v2.gguf"
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId,
                                      files: [(gguf, Self.pseudoRandom(bytes: 17 << 20))],
                                      throttle: true) {
            firstChunk.fulfill()
        }
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "download settled")
        manager.startGguf(repoId: repoId,
                          quant: GgufQuant(filename: gguf, label: "IQ2XXS")) { finished.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancel(repoId)
        await fulfillment(of: [finished], timeout: 30)

        XCTAssertNil(manager.downloads[repoId], "a cancelled download must not leave a row")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
        XCTAssertFalse(manager.hasPartialDownload(repoId),
                       "the menu would come back saying Resume over bytes we claimed to delete")
    }

    /// Resume on a row asks for what the row was started for: a GGUF repo is a shelf of quants, and the
    /// whole-repo request finds no files in it ("pick a quantization from the model's menu").
    func testRetryFetchesTheGgufQuantTheTransferWasStartedFor() async throws {
        let quant = GgufQuant(filename: "m-Q4_K_M.gguf", label: "Q4_K_M")
        let files = [(quant.filename, Self.pseudoRandom(bytes: 1 << 20)), ("m-Q8_0.gguf", Self.pseudoRandom(bytes: 1 << 20))]
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, throttle: true) {
            firstChunk.fulfill()
        }
        let manager = DownloadManager(modelsRoot: tempRoot, retryBaseDelay: 0.005)
        let stopped = expectation(description: "first try settled")
        manager.startGguf(repoId: repoId, quant: quant) { stopped.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancel(repoId)
        await fulfillment(of: [stopped], timeout: 30)

        HuggingFaceStubProtocol.serve(repo: repoId, files: files)
        let resumed = expectation(description: "retry settled")
        manager.retry(repoId: repoId) { resumed.fulfill() }
        await fulfillment(of: [resumed], timeout: 60)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed, manager.downloads[repoId]?.error ?? "")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        XCTAssertTrue(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(quant.filename)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent("m-Q8_0.gguf")))
    }

    /// Same path, sharded quant: the shards live in a subfolder, so the cleanup
    /// removes the folder — right for committed shards, and it has to hold for a
    /// folder containing only the first shard's `.partial` too.
    func testCancellingAShardedGgufQuantLeavesNoPartialBehind() async throws {
        let shards = ["Hy3-IQ1_M/Hy3-IQ1_M-00001-of-00002.gguf",
                      "Hy3-IQ1_M/Hy3-IQ1_M-00002-of-00002.gguf"]
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId,
                                      files: shards.map { ($0, Self.pseudoRandom(bytes: 9 << 20)) },
                                      throttle: true) {
            firstChunk.fulfill()
        }
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "download settled")
        manager.startGguf(repoId: repoId,
                          quant: GgufQuant(filename: shards[0], label: "IQ1_M", shards: shards)) { finished.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancel(repoId)
        await fulfillment(of: [finished], timeout: 30)

        XCTAssertNil(manager.downloads[repoId])
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        XCTAssertFalse(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent("Hy3-IQ1_M")),
                       "the quant subfolder — partials and all — goes with the cancel")
    }

    // MARK: - Pause

    func testPauseKeepsTheBytesAndResumeFinishesTheDownload() async throws {
        let files = Self.fixtureFiles()
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.start(repoId: repoId) { paused.fulfill() }
        try await waitForPartial(under: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId))
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)

        XCTAssertEqual(manager.downloads[repoId]?.status, .paused)
        XCTAssertTrue(manager.hasPartialDownload(repoId), "a pause keeps what has arrived")

        HuggingFaceStubProtocol.serve(repo: repoId, files: files)
        let resumed = expectation(description: "resumed")
        manager.retry(repoId: repoId) { resumed.fulfill() }
        await fulfillment(of: [resumed], timeout: 60)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed, manager.downloads[repoId]?.error ?? "")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        for (name, body) in files {
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name))), body)
        }
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
    }

    func testPausingAGgufQuantKeepsItsPartial() async throws {
        let quant = GgufQuant(filename: "m-Q4_K_M.gguf", label: "Q4_K_M")
        let files = [(quant.filename, Self.pseudoRandom(bytes: 17 << 20))]
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.startGguf(repoId: repoId, quant: quant) { paused.fulfill() }
        try await waitForPartial(under: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId), of: quant.filename)
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)

        XCTAssertEqual(manager.downloads[repoId]?.status, .paused)
        XCTAssertTrue(manager.hasPartialDownload(repoId))
    }

    /// A repo folder is a shelf: it can hold another quant's progress and no complete model at all.
    func testCancellingAPausedGgufQuantKeepsTheRestOfTheRepoFolder() async throws {
        let quant = GgufQuant(filename: "m-Q4_K_M.gguf", label: "Q4_K_M")
        let dir = try writeModel(repoId, [("m-Q8_0.gguf.partial", Data("half".utf8)), ("notes.txt", Data("mine".utf8))])
        HuggingFaceStubProtocol.serve(repo: repoId, files: [(quant.filename, Self.pseudoRandom(bytes: 17 << 20))],
                                      throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.startGguf(repoId: repoId, quant: quant) { paused.fulfill() }
        try await waitForPartial(under: dir, of: quant.filename)
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)

        manager.cancel(repoId)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertFalse(Self.exists(dir, quant.filename + ".partial"))
        XCTAssertFalse(Self.exists(dir, quant.filename + ".partial.parts"))
        XCTAssertTrue(Self.exists(dir, "m-Q8_0.gguf.partial"), "another quant's progress")
        XCTAssertTrue(Self.exists(dir, "notes.txt"))
    }

    func testCancellingAPausedVariantDropsItsOwnFolderOnly() async throws {
        let repoDir = try writeModel(repoId, [("notes.txt", Data("mine".utf8))])
        let variantDir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId + "-4bit")
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.fixtureFiles().map { ("4bit/" + $0.0, $0.1) },
                                      throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.startMlxVariant(repoId: repoId, variant: MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 0)) { paused.fulfill() }
        try await waitForPartial(under: variantDir)
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)

        manager.cancel(repoId)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertFalse(FileManager.default.fileExists(atPath: variantDir), "no remnant that reads as a model")
        XCTAssertTrue(Self.exists(repoDir, "notes.txt"), "the repo's own folder is not this download's")
    }

    /// After a relaunch nothing remembers the transfer: the folder's own marker names the repo and the
    /// variant, so its My Models row resumes into the same folder.
    func testAVariantPausedBeforeARelaunchResumesFromItsMyModelsRow() async throws {
        let files = Self.fixtureFiles().map { ("4bit/" + $0.0, $0.1) }
        HuggingFaceStubProtocol.serve(repo: repoId, files: files, throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)
        let paused = expectation(description: "paused")
        manager.startMlxVariant(repoId: repoId, variant: MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 0)) { paused.fulfill() }
        try await waitForPartial(under: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId + "-4bit"))
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)

        let relaunched = DownloadManager(modelsRoot: tempRoot)
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId + "-4bit")
        let row = try XCTUnwrap(DownloadManager.makeLocalModels(atDir: dir, displayName: repoId + "-4bit",
                                                                idKey: repoId + "-4bit", source: .mlxServe).first)
        XCTAssertEqual(row.defect, .interruptedDownload)
        XCTAssertTrue(ModelRowActions.showsResume(row))

        HuggingFaceStubProtocol.serve(repo: repoId, files: files)
        let resumed = expectation(description: "resumed")
        relaunched.resume(row) { resumed.fulfill() }
        await fulfillment(of: [resumed], timeout: 60)

        XCTAssertEqual(relaunched.downloads[repoId]?.status, .completed, relaunched.downloads[repoId]?.error ?? "")
        for (name, body) in files {
            let local = (dir as NSString).appendingPathComponent(String(name.dropFirst("4bit/".count)))
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: local)), body)
        }
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
    }

    /// A quant that never committed is only a `.partial`: it is listed, so it can be resumed or deleted.
    func testAnInterruptedGgufQuantIsListedBesideTheCompleteOnes() throws {
        let dir = (tempRoot as NSString).appendingPathComponent("acme/m-GGUF")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try Data(count: 2 << 20).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("m-Q8_0.gguf")))
        try Data(count: 1 << 20).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("m-Q4_K_M.gguf.partial")))

        let rows = DownloadManager.makeLocalModels(atDir: dir, displayName: "acme/m-GGUF", idKey: "acme/m-GGUF", source: .mlxServe)

        XCTAssertEqual(Set(rows.map { $0.quantFile ?? "" }), ["m-Q8_0.gguf", "m-Q4_K_M.gguf"])
        let orphan = try XCTUnwrap(rows.first { $0.quantFile == "m-Q4_K_M.gguf" })
        XCTAssertEqual(orphan.defect, .interruptedDownload)
        XCTAssertTrue(ModelRowActions.showsResume(orphan))
        XCTAssertNil(rows.first { $0.quantFile == "m-Q8_0.gguf" }?.defect)
    }

    /// Until the big file's bytes are landing, so a pause has something to keep.
    private func waitForPartial(under dir: String, of file: String = "model.safetensors") async throws {
        for _ in 0..<2000 {
            if FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(file + ".partial")) { return }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTFail("no .partial appeared under \(dir)")
    }

    // MARK: - Every entry point uses the same transport

    /// The app has SIX download entry points (`start`, both `startGguf`
    /// overloads, `startBundle`, `download`, `downloadGguf`) reached from ~14
    /// call sites across the views. They all funnel into `download` or
    /// `downloadGguf`, and those are the only two callers of `transferFile`.
    ///
    /// A seventh entry point that hand-rolled its own `dataTask` would work
    /// perfectly and silently opt out of chunking, the shared session and the
    /// token — nothing would fail, it would just be slow again. Source-audit it.
    func testEveryTransferGoesThroughTheChunkedDownloader() throws {
        let source = try String(contentsOf: Self.downloadManagerSource, encoding: .utf8)

        XCTAssertEqual(source.components(separatedBy: "try await transferFile(").count - 1, 2,
                       "expected exactly the two file loops to transfer bytes")
        for banned in ["dataTask", "downloadTask", "FileHandle(forWritingAtPath:", "URLSession.shared"] {
            XCTAssertFalse(source.contains(banned),
                           "\(banned) in DownloadManager bypasses DownloadSession.shared / the chunked path")
        }
        // Anything that reaches Hugging Face carries the token.
        XCTAssertFalse(source.contains("URLRequest(url:") && !source.contains("hfApiRequest"),
                       "a bare URLRequest to HF skips the Authorization header")
    }

    /// The same class guard one level up: no OTHER service may fetch from
    /// huggingface.co on its own session — that's how a surface silently loses
    /// the token and starts eating rate limits.
    func testNoServiceFetchesHuggingFaceOutsideTheSharedSession() throws {
        let fm = FileManager.default
        let walker = try XCTUnwrap(fm.enumerator(at: Self.sourcesRoot, includingPropertiesForKeys: nil))
        var offenders: [String] = []
        // FILE scope, not line scope: the URL is almost always built a line or
        // two above the fetch, so a line-level check passes vacuously.
        for case let url as URL in walker where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            guard text.contains("huggingface.co"), text.contains("URLSession.shared") else { continue }
            offenders.append(url.lastPathComponent)
        }
        XCTAssertTrue(offenders.isEmpty,
                      "fetch HF off the shared session (no token → rate limits, no keep-alive): \(offenders)")
    }

    private static var sourcesRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()    // MLXCoreTests
            .deletingLastPathComponent()    // Tests
            .deletingLastPathComponent()    // app
            .appendingPathComponent("Sources/MLXServe")
    }

    private static var downloadManagerSource: URL {
        sourcesRoot.appendingPathComponent("Services/DownloadManager.swift")
    }

    // MARK: - Resume disk-space pre-check

    func testResumeDiskSpacePrecheckCountsOnlyRemainingBytes() async throws {
        // Bar: resuming a partially downloaded model must succeed when free
        // space covers the remaining bytes, even if free space is smaller than
        // the model's full size.
        let shard1 = Self.pseudoRandom(bytes: 6 << 20)
        let shard2 = Self.pseudoRandom(bytes: 4 << 20)
        let files: [(String, Data)] = [
            ("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
            ("tokenizer.json", Data(#"{"version":"1.0"}"#.utf8)),
            ("model-00001-of-00002.safetensors", shard1),
            ("model-00002-of-00002.safetensors", shard2),
        ]
        HuggingFaceStubProtocol.serve(repo: repoId, files: files)

        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        // Shard 1 already complete; shard 2 half-written via chunked sidecar.
        let shard1Path = (dir as NSString).appendingPathComponent("model-00001-of-00002.safetensors")
        try shard1.write(to: URL(fileURLWithPath: shard1Path))

        let shard2Partial = (dir as NSString).appendingPathComponent("model-00002-of-00002.safetensors.partial")
        let half = shard2.count / 2
        try shard2.prefix(half).write(to: URL(fileURLWithPath: shard2Partial))
        let state = ChunkedResumeState(
            fileSize: Int64(shard2.count),
            chunks: [
                .init(start: 0, end: Int64(half - 1), done: Int64(half)),
                .init(start: Int64(half), end: Int64(shard2.count - 1), done: 0),
            ]
        )
        state.save(forPartial: shard2Partial)

        // Total is ~10 MB; ~2 MB remains; 5 MB is free.
        let manager = DownloadManager(modelsRoot: tempRoot, availableDiskSpace: { _ in 5 << 20 })
        await manager.download(repoId: repoId, alertOnFailure: false)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed,
                       "error: \(manager.downloads[repoId]?.error ?? "-")")
        for (name, body) in files {
            let landed = try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
            XCTAssertEqual(landed, body, "\(name) mismatch after resumed download")
        }
    }

    func testResumeDiskSpacePrecheckRejectsWhenRemainingExceedsFreeSpace() async throws {
        // Bar: when free space is below the remaining bytes, pre-check still
        // fails and reports the remaining need rather than the full model size.
        let shard1 = Self.pseudoRandom(bytes: 6 << 20)
        let shard2 = Self.pseudoRandom(bytes: 4 << 20)
        let files: [(String, Data)] = [
            ("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
            ("model-00001-of-00002.safetensors", shard1),
            ("model-00002-of-00002.safetensors", shard2),
        ]
        HuggingFaceStubProtocol.serve(repo: repoId, files: files)

        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try shard1.write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model-00001-of-00002.safetensors")))

        let shard2Partial = (dir as NSString).appendingPathComponent("model-00002-of-00002.safetensors.partial")
        let half = shard2.count / 2
        try shard2.prefix(half).write(to: URL(fileURLWithPath: shard2Partial))

        let manager = DownloadManager(modelsRoot: tempRoot, availableDiskSpace: { _ in 1 << 20 })
        await manager.download(repoId: repoId, alertOnFailure: false)

        XCTAssertEqual(manager.downloads[repoId]?.status, .failed)
        let msg = try XCTUnwrap(manager.downloads[repoId]?.error)
        XCTAssertTrue(msg.contains("Not enough disk space"), "unexpected error: \(msg)")
        XCTAssertTrue(msg.contains("Need 2 MB"),
                      "error should report remaining ~2 MB rather than full ~10 MB, got: \(msg)")
    }

    func testGgufResumeDiskSpacePrecheckCountsOnlyRemainingBytes() async throws {
        // Bar: sharded GGUF resume uses remaining bytes for its pre-check too.
        let shard1 = Self.pseudoRandom(bytes: 6 << 20)
        let shard2 = Self.pseudoRandom(bytes: 4 << 20)
        let s1 = "q4/model-00001-of-00002.gguf"
        let s2 = "q4/model-00002-of-00002.gguf"
        HuggingFaceStubProtocol.serve(repo: repoId, files: [(s1, shard1), (s2, shard2)])

        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        let sub = (dir as NSString).appendingPathComponent("q4")
        try FileManager.default.createDirectory(atPath: sub, withIntermediateDirectories: true)
        try shard1.write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(s1)))
        try shard2.prefix(shard2.count / 2).write(
            to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(s2 + ".partial"))
        )

        // Total is 10 MB; 2 MB remains; 5 MB is free.
        let manager = DownloadManager(modelsRoot: tempRoot, availableDiskSpace: { _ in 5 << 20 })
        await manager.downloadGguf(repoId: repoId, files: [s1, s2])

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed,
                       "error: \(manager.downloads[repoId]?.error ?? "-")")
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(s1))), shard1)
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(s2))), shard2)
    }

    // MARK: - Resume from a My Models row

    /// Cancel while Hugging Face is still being asked: nothing has been written, so nothing may go. Here the row
    /// is a copy in another folder, and the models folder holds a complete one under the same repo name.
    func testCancellingAResumeBeforeTheTransferKeepsEveryFile() async throws {
        let dir = (tempRoot as NSString).appendingPathComponent("elsewhere/\(repoId)")
        let model = try writeInterrupted(at: dir)
        let other = try writeModel(repoId, [("installed.safetensors", Data("weights".utf8))])
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.resumeFiles())
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "resume settled")
        manager.resume(model) { finished.fulfill() }
        manager.cancel(repoId)
        await fulfillment(of: [finished], timeout: 10)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertTrue(Self.exists(other, "installed.safetensors"), "another copy of the model")
        XCTAssertTrue(Self.exists(dir, "done.safetensors"), "a finished shard")
    }

    func testAResumePausedBeforeTheTransferStaysPausedUntilRetried() async throws {
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        let model = try writeInterrupted(at: dir)
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.resumeFiles())
        let manager = DownloadManager(modelsRoot: tempRoot)

        let paused = expectation(description: "paused")
        manager.resume(model) { paused.fulfill() }
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 10)
        XCTAssertEqual(manager.downloads[repoId]?.status, .paused)
        XCTAssertFalse(Self.exists(dir, "model.safetensors"))

        let finished = expectation(description: "retried")
        manager.retry(repoId: repoId) { finished.fulfill() }
        await fulfillment(of: [finished], timeout: 30)
        XCTAssertEqual(manager.downloads[repoId]?.status, .completed, manager.downloads[repoId]?.error ?? "")
        XCTAssertTrue(Self.exists(dir, "model.safetensors"))
    }

    func testCancellingAPausedResumeKeepsFinishedFiles() async throws {
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        let model = try writeInterrupted(at: dir)
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId, files: Self.resumeFiles(), throttle: true) { firstChunk.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)

        let paused = expectation(description: "paused")
        manager.resume(model) { paused.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.pause(repoId)
        await fulfillment(of: [paused], timeout: 30)
        XCTAssertEqual(manager.downloads[repoId]?.status, .paused)

        manager.cancel(repoId)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertTrue(Self.exists(dir, "done.safetensors"))
        XCTAssertTrue(Self.exists(dir, "config.json"))
        XCTAssertTrue(Self.strays(in: dir).isEmpty, "left behind: \(Self.strays(in: dir))")
    }

    /// The listing answers the check, then fails when the transfer asks which shards to fetch.
    func testAResumeWhoseSecondListingFailsEndsAsFailed() async throws {
        let file = "m-Q4_K_M.gguf"
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        _ = try writeModel(repoId, [(file + ".partial", Data())])
        HuggingFaceStubProtocol.serve(repo: repoId, files: [(file, Self.pseudoRandom(bytes: 1 << 20))],
                                      listingsBeforeFailure: 1)
        let manager = QuietManager(modelsRoot: tempRoot)

        let finished = expectation(description: "resume settled")
        manager.resume(quantModel(dir, file)) { finished.fulfill() }
        await fulfillment(of: [finished], timeout: 10)

        XCTAssertEqual(manager.downloads[repoId]?.status, .failed)
        XCTAssertEqual(manager.alerts, ["Could not reach Hugging Face."])
    }

    /// Cancel drops the resumed quant's own partial, not the progress of another quant in the same folder.
    func testCancellingAResumedQuantKeepsASiblingsPartial() async throws {
        let file = "m-Q4_K_M.gguf", sibling = "m-Q8_0.gguf"
        let dir = try writeModel(repoId, [(file + ".partial", Data()), (sibling + ".partial", Data("kept".utf8))])
        let firstChunk = expectation(description: "first data chunk sent")
        HuggingFaceStubProtocol.serve(repo: repoId,
                                      files: [(file, Self.pseudoRandom(bytes: 1 << 20)),
                                              (sibling, Self.pseudoRandom(bytes: 1 << 20))],
                                      throttle: true) { firstChunk.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "resume settled")
        manager.resume(quantModel(dir, file)) { finished.fulfill() }
        await fulfillment(of: [firstChunk], timeout: 10)
        manager.cancel(repoId)
        await fulfillment(of: [finished], timeout: 30)

        XCTAssertNil(manager.downloads[repoId])
        XCTAssertFalse(Self.exists(dir, file + ".partial"))
        XCTAssertTrue(Self.exists(dir, sibling + ".partial"))
    }

    /// The sibling's row offers its trash while another quant downloads, so deleting it must leave that
    /// download alone: its folder, its partial and its row.
    func testDeletingASiblingQuantLeavesTheRunningDownloadAlone() async throws {
        let wanted = "m-Q4_K_M.gguf", sibling = "m-Q8_0.gguf"
        let dir = try writeModel(repoId, [(sibling, Self.pseudoRandom(bytes: 1 << 20))])
        HuggingFaceStubProtocol.serve(repo: repoId,
                                      files: [(wanted, Self.pseudoRandom(bytes: 1 << 20)),
                                              (sibling, Self.pseudoRandom(bytes: 1 << 20))],
                                      throttle: true)
        let manager = DownloadManager(modelsRoot: tempRoot)

        let finished = expectation(description: "download settled")
        manager.startGguf(repoId: repoId, quant: GgufQuant(filename: wanted, label: "Q4_K_M")) { finished.fulfill() }
        try await waitForPartial(under: dir, of: wanted)
        XCTAssertNil(ModelRowActions.transfer(for: quantModel(dir, sibling), in: manager.downloads))
        XCTAssertNotNil(ModelRowActions.transfer(for: quantModel(dir, wanted), in: manager.downloads))

        manager.deleteModel(quantModel(dir, sibling))

        XCTAssertEqual(manager.downloads[repoId]?.status, .downloading)
        XCTAssertTrue(Self.exists(dir, wanted + ".partial"))
        await fulfillment(of: [finished], timeout: 30)
        XCTAssertEqual(manager.downloads[repoId]?.status, .completed, manager.downloads[repoId]?.error ?? "")
        XCTAssertTrue(Self.exists(dir, wanted))
        XCTAssertFalse(Self.exists(dir, sibling))
    }

    /// Records failure alerts: a modal one would hang the run.
    private final class QuietManager: DownloadManager {
        var alerts: [String] = []
        override func presentFailureAlert(repoId: String, message: String) { alerts.append(message) }
    }

    private static func resumeFiles() -> [(String, Data)] {
        fixtureFiles() + [("done.safetensors", pseudoRandom(bytes: 1 << 20))]
    }

    /// A download that stopped: everything but the big shard is on disk.
    private func writeInterrupted(at dir: String) throws -> LocalModel {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        for (name, body) in Self.resumeFiles() where name != "model.safetensors" {
            try body.write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
        return LocalModel(id: "custom:\(repoId)", name: repoId, path: dir, sizeFormatted: "1 MB",
                          modelType: "llama", source: .custom, kind: .base, defect: .missingShards)
    }

    private func quantModel(_ dir: String, _ file: String) -> LocalModel {
        LocalModel(id: "mlxServe:\(repoId)#\(file)", name: repoId,
                   path: (dir as NSString).appendingPathComponent(file), sizeFormatted: "1 MB",
                   modelType: "gguf", source: .mlxServe, kind: .base, quantFile: file)
    }

    private static func exists(_ dir: String, _ file: String) -> Bool {
        FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(file))
    }

    func testRemainingBytesToDownloadEdgeCases() throws {
        // Bar: completed exact-size files contribute 0; mismatched files,
        // corrupt sidecars, and missing files count full size; valid partials
        // deduct banked bytes and clamp at 0.
        let dir = (tempRoot as NSString).appendingPathComponent("remaining-edge")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)

        // Complete exact-size file -> 0 remaining
        try Data(count: 100).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("done.bin")))
        // Mismatched-size existing file -> full 200 remaining (will be overwritten)
        try Data(count: 50).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("stale.bin")))
        // Valid chunked sidecar -> 300 - 120 = 180 remaining
        let chunkedPartial = (dir as NSString).appendingPathComponent("chunked.bin.partial")
        try Data(count: 300).write(to: URL(fileURLWithPath: chunkedPartial))
        ChunkedResumeState(
            fileSize: 300,
            chunks: [
                .init(start: 0, end: 149, done: 120),
                .init(start: 150, end: 299, done: 0),
            ]
        ).save(forPartial: chunkedPartial)
        // Corrupt sidecar -> full 400 remaining (resolvePlan wipes .partial)
        let badPartial = (dir as NSString).appendingPathComponent("bad.bin.partial")
        try Data(count: 250).write(to: URL(fileURLWithPath: badPartial))
        try Data("not-json".utf8).write(to: URL(fileURLWithPath: ChunkedResumeState.sidecarPath(forPartial: badPartial)))
        // Plain single-stream partial larger than expected -> clamped to 0
        try Data(count: 90).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("over.bin.partial")))

        let remaining = DownloadManager.remainingBytesToDownload(
            files: [
                ("done.bin", 100),
                ("stale.bin", 200),
                ("chunked.bin", 300),
                ("bad.bin", 400),
                ("over.bin", 80),
                ("fresh.bin", 50),
                ("unknown.bin", 0),
            ],
            in: dir
        )
        XCTAssertEqual(remaining, 200 + 180 + 400 + 50)
    }

    // MARK: - Helpers

    /// A repo shaped like a real one: small metadata files plus one shard big
    /// enough that the planner splits it (the 8 MB floor is the real one).
    private static func fixtureFiles() -> [(String, Data)] {
        [
            ("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
            ("tokenizer.json", Data(#"{"version":"1.0"}"#.utf8)),
            ("model.safetensors", pseudoRandom(bytes: 17 << 20)),
        ]
    }

    /// Built once per process: the tests only need SOME incompressible bytes,
    /// and regenerating them per test is most of this class's wall time.
    private static let noise = makeNoise(bytes: 17 << 20)

    /// Anything that isn't a committed file — a stranded `.partial`, an orphan
    /// chunk sidecar.
    private static func strays(in dir: String) -> [String] {
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
        return entries.filter { $0.contains(".partial") }
    }

    private static func pseudoRandom(bytes count: Int) -> Data {
        precondition(count <= noise.count)
        return noise.prefix(count)
    }

    private static func makeNoise(bytes count: Int) -> Data {
        var out = Data(count: count)
        var seed: UInt64 = 0xD1B54A32D192ED03
        out.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt64.self)
            for i in 0..<(count / 8) {
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                p[i] = seed ^ (seed >> 29)
            }
        }
        return out
    }
}

// MARK: - Stub Hugging Face origin

/// Answers the two endpoints the download loop speaks: the recursive tree
/// listing and `resolve/main/<path>` with real Range semantics.
final class HuggingFaceStubProtocol: URLProtocol {
    struct Recorded { let path: String; let range: String? }

    private static let lock = NSLock()
    private static var repos: [String: [(String, Data)]] = [:]
    private static var throttle = false
    private static var shardChunkFailuresLeft = 0
    private static var listingsLeft: Int?
    private static var recorded: [Recorded] = []
    private static var onFirstData: (@Sendable () -> Void)?
    private static var generation: UInt64 = 0
    private static let streamQueue = DispatchQueue(label: "hf.stub.stream", qos: .userInitiated)

    /// `listingsBeforeFailure`: the tree listing answers that many times, then 500.
    static func serve(repo: String, files: [(String, Data)], throttle: Bool = false,
                      failFirstNShardChunks: Int = 0, listingsBeforeFailure: Int? = nil,
                      onFirstData: (@Sendable () -> Void)? = nil) {
        lock.lock(); defer { lock.unlock() }
        self.generation &+= 1
        self.repos = repo.isEmpty ? [:] : [repo: files]
        self.throttle = throttle
        self.shardChunkFailuresLeft = failFirstNShardChunks
        self.listingsLeft = listingsBeforeFailure
        self.recorded = []
        self.onFirstData = onFirstData
    }

    /// Several repos at once — for a download that pulls a companion (a Gemma 4
    /// model and its assistant drafter).
    static func serve(repos: [String: [(String, Data)]], throttle: Bool = false) {
        lock.lock(); defer { lock.unlock() }
        self.generation &+= 1
        self.repos = repos
        self.throttle = throttle
        self.shardChunkFailuresLeft = 0
        self.listingsLeft = nil
        self.recorded = []
        self.onFirstData = nil
    }

    static func reset() { serve(repo: "", files: []) }

    static func clearRequests() {
        lock.lock(); defer { lock.unlock() }
        recorded = []
    }

    static var requests: [Recorded] {
        lock.lock(); defer { lock.unlock() }
        return recorded
    }

    override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "huggingface.co" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    private let stopLock = NSLock()
    private var stopped = false
    private var isStopped: Bool { stopLock.withLock { stopped } }
    override func stopLoading() {
        stopLock.withLock { stopped = true }
    }

    override func startLoading() {
        guard let url = request.url else { return }
        let path = url.path
        let range = request.value(forHTTPHeaderField: "Range")
        Self.lock.lock()
        Self.recorded.append(Recorded(path: path, range: range))
        let repos = Self.repos
        let throttle = Self.throttle
        let gen = Self.generation
        Self.lock.unlock()

        if path.hasPrefix("/api/models/") {
            // /api/models/<org>/<name>/tree/main
            let repo = path.dropFirst("/api/models/".count).split(separator: "/").prefix(2).joined(separator: "/")
            guard let files = repos[repo] else {
                send(status: 404, body: Data(), headers: [:])
                return
            }
            let refused = Self.lock.withLock {
                guard let left = Self.listingsLeft else { return false }
                Self.listingsLeft = max(left - 1, 0)
                return left == 0
            }
            if refused {
                send(status: 500, body: Data(), headers: [:])
                return
            }
            let entries = files.map { ["type": "file", "path": $0.0, "size": $0.1.count] as [String: Any] }
            send(status: 200, body: try! JSONSerialization.data(withJSONObject: entries), headers: [:])
            return
        }

        guard let (repo, files) = repos.first(where: { path.hasPrefix("/\($0.key)/resolve/main/") }),
              let body = files.first(where: { $0.0 == String(path.dropFirst("/\(repo)/resolve/main/".count)) })?.1 else {
            send(status: 404, body: Data(), headers: [:])
            return
        }

        // Injected transient failure, spent one chunk at a time.
        if path.hasSuffix("model.safetensors") {
            let shouldFail: Bool = {
                Self.lock.lock(); defer { Self.lock.unlock() }
                guard Self.shardChunkFailuresLeft > 0 else { return false }
                Self.shardChunkFailuresLeft -= 1
                return true
            }()
            if shouldFail {
                client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
                return
            }
        }

        if request.httpMethod == "HEAD" {
            send(status: 200, body: Data(), headers: ["Content-Length": "\(body.count)"], bodyless: true)
            return
        }

        var status = 200
        var slice = body
        var headers: [String: String] = [:]
        if let range, let (start, end) = Self.parseRange(range, size: body.count) {
            status = 206
            slice = body.subdata(in: start..<(end + 1))
            headers["Content-Range"] = "bytes \(start)-\(end)/\(body.count)"
        }
        headers["Content-Length"] = "\(slice.count)"
        send(status: status, body: slice, headers: headers, throttle: throttle, generation: gen)
    }

    private func send(status: Int, body: Data, headers: [String: String],
                      bodyless: Bool = false, throttle: Bool = false, generation: UInt64 = 0) {
        guard let url = request.url,
              let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1",
                                             headerFields: headers) else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        if bodyless || body.isEmpty {
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let notifyOnData = url.path.contains("/resolve/")
        if !throttle {
            var i = 0
            let step = 64 << 10
            while i < body.count {
                if isStopped { return }
                let j = min(i + step, body.count)
                client?.urlProtocol(self, didLoad: body.subdata(in: i..<j))
                if notifyOnData { fireFirstDataIfMatching(generation: generation) }
                i = j
            }
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        deliverThrottledChunk(body: body, offset: 0, notifyOnData: notifyOnData, generation: generation)
    }

    private func deliverThrottledChunk(body: Data, offset: Int, notifyOnData: Bool, generation: UInt64) {
        if isStopped { return }
        let step = 64 << 10
        let next = min(offset + step, body.count)
        client?.urlProtocol(self, didLoad: body.subdata(in: offset..<next))
        if notifyOnData { fireFirstDataIfMatching(generation: generation) }
        if next >= body.count {
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        Self.streamQueue.asyncAfter(deadline: .now() + 0.02) { [weak self] in
            self?.deliverThrottledChunk(body: body, offset: next, notifyOnData: notifyOnData, generation: generation)
        }
    }

    private func fireFirstDataIfMatching(generation: UInt64) {
        let cb: (@Sendable () -> Void)? = Self.lock.withLock {
            guard Self.generation == generation else { return nil }
            let f = Self.onFirstData
            Self.onFirstData = nil
            return f
        }
        cb?()
    }

    private static func parseRange(_ header: String, size: Int) -> (Int, Int)? {
        guard header.hasPrefix("bytes="), size > 0 else { return nil }
        let parts = header.dropFirst("bytes=".count).split(separator: "-", omittingEmptySubsequences: false)
        guard let start = Int(parts.first ?? ""), start < size else { return nil }
        let end = parts.count > 1 ? (Int(parts[1]) ?? size - 1) : size - 1
        return (start, min(end, size - 1))
    }
}

/// The running server only scans at boot, so every finished transfer has to say so, once.
@MainActor
final class DownloadLandedNotificationTests: XCTestCase {
    private var tempRoot: String!
    private var savedSession: URLSession!

    override func setUpWithError() throws {
        tempRoot = NSTemporaryDirectory() + "mlx-serve-landed-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: tempRoot, withIntermediateDirectories: true)
        savedSession = DownloadSession.shared
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HuggingFaceStubProtocol.self]
        DownloadSession.shared = URLSession(configuration: config)
        let files = [("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
                     ("model.safetensors", Data(count: 1024))]
        HuggingFaceStubProtocol.serve(repos: ["acme/one": files, "acme/two": files])
    }

    override func tearDownWithError() throws {
        DownloadSession.shared.invalidateAndCancel()
        DownloadSession.shared = savedSession
        HuggingFaceStubProtocol.reset()
        try? FileManager.default.removeItem(atPath: tempRoot)
    }

    func testATwoPartBundleNotifiesOnce() async {
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }
        let parts = ["acme/one", "acme/two"].map {
            MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: ["config.json"])
        }
        let bundle = MediaBundle(id: "pair", displayName: "Pair", components: parts, sizeEstimateGB: 0)

        await withCheckedContinuation { done in manager.startBundle(bundle) { done.resume() } }

        XCTAssertEqual(manager.downloads["acme/two"]?.status, .completed)
        XCTAssertEqual(notified, 1)
    }

    func testAFailedDownloadBesideABundleDoesNotRescanBeforeTheBundleLands() async throws {
        final class QuietDownloadManager: DownloadManager {
            override func presentFailureAlert(repoId: String, message: String) {}
        }
        let files = [("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
                     ("model.safetensors", Data(count: 4 << 20))]
        HuggingFaceStubProtocol.serve(repos: ["acme/one": files, "acme/two": files], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }
        let parts = ["acme/one", "acme/two"].map {
            MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: ["config.json"])
        }
        let bundle = MediaBundle(id: "pair", displayName: "Pair", components: parts, sizeEstimateGB: 0)

        let firstLanded = expectation(description: "the first component lands")
        firstLanded.assertForOverFulfill = false
        let watch = manager.$downloads.sink {
            if $0["acme/one"]?.status == .completed { firstLanded.fulfill() }
        }
        defer { watch.cancel() }
        var bundleDone = false
        manager.startBundle(bundle) { bundleDone = true }
        await fulfillment(of: [firstLanded], timeout: 30)

        let failed = expectation(description: "the unrelated download fails")
        manager.start(repoId: "acme/missing") { failed.fulfill() }
        await fulfillment(of: [failed], timeout: 30)

        XCTAssertEqual(manager.downloads["acme/missing"]?.status, .failed)
        XCTAssertFalse(bundleDone, "the second component is still transferring")
        XCTAssertEqual(notified, 0, "the bundle has not landed yet")

        for _ in 0..<300 where !bundleDone {
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        XCTAssertTrue(bundleDone)
        XCTAssertEqual(notified, 1, "exactly one rescan, when the whole bundle lands")
    }

    func testAPlainDownloadNotifiesAndAFailedOneDoesNot() async {
        /// The real alert is modal: it would wait for a click.
        final class QuietDownloadManager: DownloadManager {
            var failures: [String] = []
            override func presentFailureAlert(repoId: String, message: String) { failures.append(repoId) }
        }
        let manager = QuietDownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }

        await withCheckedContinuation { done in manager.start(repoId: "acme/one") { done.resume() } }
        XCTAssertEqual(notified, 1)

        await withCheckedContinuation { done in manager.start(repoId: "acme/missing") { done.resume() } }
        XCTAssertEqual(manager.downloads["acme/missing"]?.status, .failed)
        XCTAssertEqual(manager.failures, ["acme/missing"])
        XCTAssertEqual(notified, 1)
    }

    func testARestartedDownloadStillNotifies() async {
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }
        var finished = 0

        await withCheckedContinuation { done in
            let end: @MainActor () -> Void = { finished += 1; if finished == 2 { done.resume() } }
            manager.start(repoId: "acme/one", onFinish: end)
            manager.start(repoId: "acme/one", onFinish: end)
        }

        XCTAssertEqual(manager.downloads["acme/one"]?.status, .completed)
        XCTAssertEqual(notified, 1)
    }

    private func throttleFiles(_ names: [String]) -> [(String, Data)] {
        names.map { ($0, Data(repeating: 0x5A, count: 4 << 20)) }
    }

    private func variantFiles(_ folders: [String]) -> [(String, Data)] {
        folders.flatMap { folder in
            [("\(folder)/config.json", Data(#"{"model_type":"lfm2"}"#.utf8)),
             ("\(folder)/model.safetensors", Data(repeating: 0x5A, count: 4 << 20))]
        }
    }

    func testStartingASecondGgufQuantWhileTheCancelledOneUnwindsStillRescansOnce() async {
        let repo = "acme/shelf"
        let quantA = GgufQuant(filename: "a-Q4_K_M.gguf", label: "Q4_K_M")
        let quantB = GgufQuant(filename: "b-Q8_0.gguf", label: "Q8_0")
        let started = expectation(description: "A transfers")
        HuggingFaceStubProtocol.serve(repo: repo, files: throttleFiles([quantA.filename, quantB.filename]),
                                      throttle: true) { started.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }

        let aDone = expectation(description: "A settled")
        manager.startGguf(repoId: repo, quant: quantA) { aDone.fulfill() }
        await fulfillment(of: [started], timeout: 10)

        manager.cancel(repo)
        let bDone = expectation(description: "B settled")
        manager.startGguf(repoId: repo, quant: quantB) { bDone.fulfill() }
        await fulfillment(of: [aDone], timeout: 10)
        XCTAssertEqual(manager.downloads[repo]?.status, .downloading, "B must still be transferring after A exits")

        await fulfillment(of: [bDone], timeout: 30)
        XCTAssertEqual(manager.downloads[repo]?.status, .completed)
        XCTAssertEqual(notified, 1, "B's landing is announced once")
    }

    func testASecondGgufQuantStartedWhileTheCancelledOneUnwindsStaysCancellable() async {
        let repo = "acme/shelf"
        let quantA = GgufQuant(filename: "a-Q4_K_M.gguf", label: "Q4_K_M")
        let quantB = GgufQuant(filename: "b-Q8_0.gguf", label: "Q8_0")
        let started = expectation(description: "A transfers")
        HuggingFaceStubProtocol.serve(repo: repo, files: throttleFiles([quantA.filename, quantB.filename]),
                                      throttle: true) { started.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }

        let aDone = expectation(description: "A settled")
        manager.startGguf(repoId: repo, quant: quantA) { aDone.fulfill() }
        await fulfillment(of: [started], timeout: 10)

        manager.cancel(repo)
        let bDone = expectation(description: "B settled")
        manager.startGguf(repoId: repo, quant: quantB) { bDone.fulfill() }
        await fulfillment(of: [aDone], timeout: 10)
        XCTAssertEqual(manager.downloads[repo]?.status, .downloading, "B must still be transferring after A exits")

        manager.cancel(repo)
        await fulfillment(of: [bDone], timeout: 30)
        XCTAssertNil(manager.downloads[repo], "B was cancelled")
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(quantB.filename)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(quantB.filename + ".partial")))
        XCTAssertEqual(notified, 0)
    }

    func testStartingASecondMlxVariantWhileTheCancelledOneUnwindsStillRescansOnce() async {
        let repo = "acme/shelf"
        let variantA = MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 4 << 20)
        let variantB = MlxVariant(folder: "8bit", label: "8-bit", sizeBytes: 4 << 20)
        let started = expectation(description: "A transfers")
        HuggingFaceStubProtocol.serve(repo: repo, files: variantFiles(["4bit", "8bit"]),
                                      throttle: true) { started.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }

        let aDone = expectation(description: "A settled")
        manager.startMlxVariant(repoId: repo, variant: variantA) { aDone.fulfill() }
        await fulfillment(of: [started], timeout: 10)

        manager.cancel(repo)
        let bDone = expectation(description: "B settled")
        manager.startMlxVariant(repoId: repo, variant: variantB) { bDone.fulfill() }
        await fulfillment(of: [aDone], timeout: 10)
        XCTAssertEqual(manager.downloads[repo]?.status, .downloading, "B must still be transferring after A exits")

        await fulfillment(of: [bDone], timeout: 30)
        XCTAssertEqual(manager.downloads[repo]?.status, .completed)
        XCTAssertEqual(notified, 1, "B's landing is announced once")
    }

    func testASecondMlxVariantStartedWhileTheCancelledOneUnwindsStaysCancellable() async {
        let repo = "acme/shelf"
        let variantA = MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 4 << 20)
        let variantB = MlxVariant(folder: "8bit", label: "8-bit", sizeBytes: 4 << 20)
        let started = expectation(description: "A transfers")
        HuggingFaceStubProtocol.serve(repo: repo, files: variantFiles(["4bit", "8bit"]),
                                      throttle: true) { started.fulfill() }
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }

        let aDone = expectation(description: "A settled")
        manager.startMlxVariant(repoId: repo, variant: variantA) { aDone.fulfill() }
        await fulfillment(of: [started], timeout: 10)

        manager.cancel(repo)
        let bDone = expectation(description: "B settled")
        manager.startMlxVariant(repoId: repo, variant: variantB) { bDone.fulfill() }
        await fulfillment(of: [aDone], timeout: 10)
        XCTAssertEqual(manager.downloads[repo]?.status, .downloading, "B must still be transferring after A exits")

        manager.cancel(repo)
        await fulfillment(of: [bDone], timeout: 30)
        XCTAssertNil(manager.downloads[repo], "B was cancelled")
        let destB = MlxVariantScan.localRepoId(repoId: repo, folder: variantB.folder)
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: destB)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir), "a cancelled variant leaves no folder")
        XCTAssertEqual(notified, 0)
    }

    func testPressingTheVoiceModelDownloadTwiceKeepsTheFirstTransfer() async {
        /// A failure must not open the modal alert.
        final class QuietDownloadManager: DownloadManager {
            override func presentFailureAlert(repoId: String, message: String) {}
        }
        _ = NSApplication.shared  // AppState reads NSApp
        let transferring = expectation(description: "the first transfer is under way")
        transferring.assertForOverFulfill = false
        HuggingFaceStubProtocol.serve(repo: TrayTranscript.asrRepo,
                                      files: [("model.safetensors", Data(count: 4 << 20))],
                                      throttle: true, onFirstData: { transferring.fulfill() })
        let app = AppState(startServerAtLaunch: false)
        app.downloads = QuietDownloadManager(modelsRoot: tempRoot)
        let landed = expectation(description: "the download lands")
        app.downloads.onModelsLanded = { landed.fulfill() }

        app.localModels = []
        app.fixVoiceSetup(.asrMissing)
        await fulfillment(of: [transferring], timeout: 30)
        app.localModels = []
        app.fixVoiceSetup(.asrMissing)
        await fulfillment(of: [landed], timeout: 30)

        XCTAssertEqual(HuggingFaceStubProtocol.requests.filter { $0.path.hasSuffix("/model.safetensors") }.count, 1)
    }

    private func oneRepoBundle(_ repo: String) -> MediaBundle {
        MediaBundle(id: "one:\(repo)", displayName: "One",
                    components: [MediaComponent(repo: repo, selection: .chatDefault, readyMarkers: ["model.safetensors"])],
                    sizeEstimateGB: 0)
    }

    private func serveSlowly(_ repo: String, transferring: XCTestExpectation) {
        transferring.assertForOverFulfill = false
        HuggingFaceStubProtocol.serve(repo: repo,
                                      files: [("config.json", Data(#"{"model_type":"llama"}"#.utf8)),
                                              ("model.safetensors", Data(count: 4 << 20))],
                                      throttle: true, onFirstData: { transferring.fulfill() })
    }

    func testPressingABundleDownloadTwiceKeepsTheFirstTransferAndItsNotification() async {
        let transferring = expectation(description: "the first transfer is under way")
        serveSlowly("acme/one", transferring: transferring)
        let manager = DownloadManager(modelsRoot: tempRoot)
        var notified = 0
        manager.onModelsLanded = { notified += 1 }
        let bundle = oneRepoBundle("acme/one")
        let finished = expectation(description: "the first press finishes")

        manager.startBundle(bundle) { finished.fulfill() }
        await fulfillment(of: [transferring], timeout: 30)
        manager.startBundle(bundle) {}
        await fulfillment(of: [finished], timeout: 30)

        XCTAssertEqual(manager.downloads["acme/one"]?.status, .completed)
        XCTAssertEqual(notified, 1)
        XCTAssertEqual(HuggingFaceStubProtocol.requests.filter { $0.path.hasSuffix("/model.safetensors") }.count, 1)
    }

    func testABundleStartsAgainAfterAFailureAPauseAndACancel() async {
        final class QuietDownloadManager: DownloadManager {
            override func presentFailureAlert(repoId: String, message: String) {}
        }
        let manager = QuietDownloadManager(modelsRoot: tempRoot)
        let bundle = oneRepoBundle("acme/slow")
        var watch: AnyCancellable?
        func reaching(_ status: DownloadManager.DownloadState.Status?) -> XCTestExpectation {
            let reached = expectation(description: "the row reads \(String(describing: status))")
            reached.assertForOverFulfill = false
            watch = manager.$downloads.sink { if $0["acme/slow"]?.status == status { reached.fulfill() } }
            return reached
        }

        var reached = reaching(.failed)
        manager.startBundle(bundle) {}
        await fulfillment(of: [reached], timeout: 30)

        var transferring = expectation(description: "the retry transfers")
        serveSlowly("acme/slow", transferring: transferring)
        manager.retry(repoId: "acme/slow") {}
        await fulfillment(of: [transferring], timeout: 30)

        reached = reaching(.paused)
        manager.pauseBundle(bundle)
        await fulfillment(of: [reached], timeout: 30)

        transferring = expectation(description: "the resume transfers")
        serveSlowly("acme/slow", transferring: transferring)
        manager.startBundle(bundle) {}
        await fulfillment(of: [transferring], timeout: 30)

        reached = reaching(nil)
        manager.cancelBundle(bundle)
        await fulfillment(of: [reached], timeout: 30)

        serveSlowly("acme/slow", transferring: expectation(description: "the new download transfers"))
        reached = reaching(.completed)
        manager.startBundle(bundle) {}
        await fulfillment(of: [reached], timeout: 30)
        await waitForExpectations(timeout: 30)
        watch?.cancel()
    }

    func testADownloadThatLandsWhileTheServerStartsIsScannedOnceItRuns() async throws {
        let stub = try LoopbackRecorder()
        defer { stub.cancel() }
        _ = NSApplication.shared
        let server = ServerManager()
        server.port = try await stub.start()
        server.status = .starting
        defer { server.status = .stopped }

        server.rescanModels()
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertFalse(stub.paths.contains("POST /v1/models/rescan"), "nothing to scan before it runs")
        server.forceRunning()
        for _ in 0..<100 where !stub.paths.contains("POST /v1/models/rescan") {
            try await Task.sleep(nanoseconds: 100_000_000)
        }

        XCTAssertTrue(stub.paths.contains("POST /v1/models/rescan"), "asked for: \(stub.paths)")
    }

    func testTheAppListensForLandedDownloads() {
        _ = NSApplication.shared  // AppState reads NSApp
        XCTAssertNotNil(AppState(startServerAtLaunch: false).downloads.onModelsLanded)
    }
}

/// A server on a free loopback port that answers `{}` and records each request line.
private final class LoopbackRecorder: @unchecked Sendable {
    private let listener: NWListener
    private let lock = NSLock()
    private var seen: [String] = []

    var paths: [String] {
        lock.lock(); defer { lock.unlock() }
        return seen
    }

    init() throws {
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: NWEndpoint.Host("127.0.0.1"), port: .any)
        listener = try NWListener(using: params)
    }

    func start() async throws -> UInt16 {
        listener.newConnectionHandler = { [weak self] connection in
            connection.start(queue: .global())
            connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, _, _ in
                guard let self, let data, let line = String(decoding: data, as: UTF8.self)
                    .components(separatedBy: "\r\n").first else { return connection.cancel() }
                self.lock.lock()
                self.seen.append(line.components(separatedBy: " ").prefix(2).joined(separator: " "))
                self.lock.unlock()
                let reply = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                connection.send(content: Data(reply.utf8), completion: .contentProcessed { _ in connection.cancel() })
            }
        }
        listener.start(queue: .global())
        for _ in 0..<100 {
            if let port = listener.port?.rawValue, port != 0 { return port }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        throw URLError(.cannotConnectToHost)
    }

    func cancel() { listener.cancel() }
}
