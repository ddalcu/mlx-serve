import Combine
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

/// Models ▸ Media's speech-to-text row: its parts are what the tray's Transcript switch needs.
@MainActor
final class SpeechToTextRowTests: XCTestCase {
    /// The real alert is modal: it would wait for a click.
    private final class QuietDownloadManager: DownloadManager {
        override func presentFailureAlert(repoId: String, message: String) { XCTFail("\(repoId): \(message)") }
    }

    private var root: String!
    private var savedSession: URLSession!
    private let bundle = SpeechToTextPreset().bundle
    private var asr: String { bundle.components[0].repo }
    private var aligner: String { bundle.components[1].repo }
    private var diarizer: String { bundle.components[2].repo }
    private let files = [("config.json", Data(#"{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_asr"}}"#.utf8)),
                         ("model.safetensors", Data(count: 8 << 20))]

    override func setUpWithError() throws {
        root = NSTemporaryDirectory() + "mlx-serve-stt-\(UUID().uuidString)"
        savedSession = DownloadSession.shared
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HuggingFaceStubProtocol.self]
        DownloadSession.shared = URLSession(configuration: config)
    }

    override func tearDownWithError() throws {
        DownloadSession.shared.invalidateAndCancel()
        DownloadSession.shared = savedSession
        HuggingFaceStubProtocol.reset()
        try? FileManager.default.removeItem(atPath: root)
    }

    private func serve(_ repos: [String], throttle: Bool = false) {
        HuggingFaceStubProtocol.serve(repos: Dictionary(uniqueKeysWithValues: repos.map { ($0, files) }), throttle: throttle)
    }

    private func dir(_ repo: String) -> String { DownloadManager.newLayoutDir(rootDir: root, repoId: repo) }

    private func exists(_ repo: String) -> Bool { FileManager.default.fileExists(atPath: dir(repo)) }

    private func install(_ repo: String) throws {
        try FileManager.default.createDirectory(atPath: dir(repo), withIntermediateDirectories: true)
        for (name, body) in files { try body.write(to: URL(fileURLWithPath: dir(repo) + "/" + name)) }
        // The add-ons are not speech models to the library scan.
        let addOns = [aligner: #"{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_forced_aligner"}}"#,
                      diarizer: #"{"model_type":"nemotron_diarization"}"#]
        try addOns[repo]?.write(toFile: dir(repo) + "/config.json", atomically: true, encoding: .utf8)
    }

    private func installed() -> [LocalModel] { DownloadManager.mlxServeModels(inRoots: [root]) }

    private func listings(of repo: String) -> Int {
        HuggingFaceStubProtocol.requests.filter { $0.path.hasPrefix("/api/models/\(repo)/") }.count
    }

    private func waitForTransfer(of repo: String) async throws {
        let deadline = Date().addingTimeInterval(20)
        while !FileManager.default.fileExists(atPath: dir(repo) + "/model.safetensors.partial") {
            guard Date() < deadline else { return XCTFail("\(repo) never started") }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
    }

    /// The row's Download; the expectation is met when the `transfers` it starts have ended.
    private func pressDownload(_ manager: DownloadManager, transfers: Int = 1) -> XCTestExpectation {
        let finished = expectation(description: "row")
        finished.expectedFulfillmentCount = transfers
        manager.startModel(of: bundle) { finished.fulfill() }
        return finished
    }

    func testDownloadingTheRowLandsEveryPackTheTranscriptNeeds() async throws {
        let repos = TrayTranscript.requiredPacks(for: .combo).map(\.repo)
        serve(repos)
        let manager = QuietDownloadManager(modelsRoot: root)

        await fulfillment(of: [pressDownload(manager)], timeout: 60)

        for repo in repos {
            XCTAssertEqual(manager.downloads[repo]?.status, .completed, repo)
        }
        XCTAssertTrue(manager.bundleReady(bundle))
    }

    /// Voice setup's Download while the row is already fetching the same repo: one writer per `.partial`.
    func testARepoTheRowIsFetchingIsNotStartedAgain() async throws {
        serve([asr, aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let row = pressDownload(manager)
        try await waitForTransfer(of: asr)

        manager.start(repoId: asr) {}
        await fulfillment(of: [row], timeout: 60)

        // The download and its drafter lookup; a second writer lists again.
        XCTAssertEqual(listings(of: asr), 2)
    }

    func testAModelDownloadLeavesTheAddOnsTheRowIsFetching() async throws {
        try install(asr)
        serve([asr, aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let row = pressDownload(manager, transfers: 2)
        try await waitForTransfer(of: aligner)
        let again = expectation(description: "asr")

        manager.start(repoId: asr) { again.fulfill() }
        await fulfillment(of: [row, again], timeout: 60)

        XCTAssertEqual(listings(of: aligner), 2)
        XCTAssertEqual(listings(of: diarizer), 2)
    }

    func testWithTheModelOnDiskTheRowFetchesOnlyWhatIsMissing() async throws {
        try install(asr)
        try install(aligner)
        serve([asr, aligner, diarizer])
        let manager = QuietDownloadManager(modelsRoot: root)
        XCTAssertFalse(manager.bundleReady(bundle))

        await fulfillment(of: [pressDownload(manager)], timeout: 60)

        XCTAssertEqual(listings(of: asr), 0)
        XCTAssertEqual(listings(of: aligner), 0)
        XCTAssertTrue(manager.bundleReady(bundle))
    }

    /// A quit mid add-on leaves its config and no weights: installed by name, missing in fact.
    func testAModelDownloadFinishesAHalfDownloadedAddOn() async throws {
        try FileManager.default.createDirectory(atPath: dir(aligner), withIntermediateDirectories: true)
        try files[0].1.write(to: URL(fileURLWithPath: dir(aligner) + "/config.json"))
        serve([asr, aligner, diarizer])
        let manager = QuietDownloadManager(modelsRoot: root)

        await fulfillment(of: [pressDownload(manager)], timeout: 60)

        XCTAssertTrue(manager.bundleReady(bundle))
    }

    func testRetryAfterAnAddOnFailedFetchesOnlyIt() async throws {
        serve([asr, diarizer])
        let manager = QuietDownloadManager(modelsRoot: root)
        await fulfillment(of: [pressDownload(manager)], timeout: 60)
        XCTAssertEqual(manager.activeBundleComponent(bundle)?.state.status, .failed)
        XCTAssertFalse(manager.bundleReady(bundle))
        serve([asr, aligner, diarizer])

        await fulfillment(of: [pressDownload(manager)], timeout: 60)

        XCTAssertEqual(listings(of: asr), 0)
        XCTAssertTrue(manager.bundleReady(bundle))
    }

    func testAPausedModelDownloadResumesWithItsAddOns() async throws {
        serve([asr, aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let paused = pressDownload(manager)
        try await waitForTransfer(of: asr)

        manager.pause(asr)
        await fulfillment(of: [paused], timeout: 60)
        XCTAssertEqual(manager.downloads[asr]?.status, .paused)
        XCTAssertNil(manager.downloads[aligner])

        let resumed = expectation(description: "resumed")
        manager.retry(repoId: asr) { resumed.fulfill() }
        await fulfillment(of: [resumed], timeout: 60)
        XCTAssertTrue(manager.bundleReady(bundle))
    }

    /// The Downloads tab's X on an add-on that is arriving behind its model.
    func testCancellingAnAddOnsRowStopsItsFetch() async throws {
        serve([asr, aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let finished = pressDownload(manager)
        try await waitForTransfer(of: aligner)

        manager.cancel(aligner)
        await fulfillment(of: [finished], timeout: 60)

        XCTAssertNil(manager.downloads[aligner])
        XCTAssertFalse(exists(aligner))
        XCTAssertTrue(exists(asr))
    }

    func testCancelStopsAPartStartedOutsideTheRow() async throws {
        serve([aligner], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let finished = expectation(description: "aligner")
        manager.start(repoId: aligner) { finished.fulfill() }
        try await waitForTransfer(of: aligner)

        manager.cancelBundle(bundle)
        await fulfillment(of: [finished], timeout: 60)

        XCTAssertNil(manager.downloads[aligner])
        XCTAssertFalse(exists(aligner))
    }

    func testCancelStopsTheCompanionsAnAsrDownloadIsFetching() async throws {
        serve([asr, aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let finished = pressDownload(manager)
        try await waitForTransfer(of: aligner)

        manager.cancelBundle(bundle)
        await fulfillment(of: [finished], timeout: 60)

        XCTAssertNil(manager.downloads[aligner])
        XCTAssertNil(manager.downloads[diarizer])
        XCTAssertFalse(exists(aligner))
        XCTAssertFalse(exists(diarizer))
        XCTAssertTrue(exists(asr), "a part already landed stays")
    }

    func testCancellingAnotherBundleLeavesAPartsOwnDownloadRunning() async throws {
        serve(["acme/model", "acme/encoder"], throttle: true)
        let other = MediaBundle(id: "test:other", displayName: "other", components: ["acme/model", "acme/encoder"].map {
            MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: ["config.json"])
        }, sizeEstimateGB: 0)
        let manager = QuietDownloadManager(modelsRoot: root)
        let finished = expectation(description: "encoder")
        manager.start(repoId: "acme/encoder") { finished.fulfill() }
        try await waitForTransfer(of: "acme/encoder")

        manager.cancelBundle(other)
        await fulfillment(of: [finished], timeout: 60)

        XCTAssertEqual(manager.downloads["acme/encoder"]?.status, .completed)
    }

    func testDeletingTheRowRemovesEveryPart() throws {
        for repo in [asr, aligner, diarizer] { try install(repo) }

        let manager = QuietDownloadManager(modelsRoot: root)
        XCTAssertEqual(manager.bundleDeletion(bundle, models: installed()), [asr, aligner, diarizer])
        manager.deleteBundle(bundle, models: installed())

        XCTAssertFalse(exists(asr))
        XCTAssertFalse(exists(aligner))
        XCTAssertFalse(exists(diarizer))
    }

    func testDeletingAnotherBundleKeepsItsDependencies() throws {
        try install("acme/model")
        try install("acme/encoder")
        let other = MediaBundle(id: "test:other", displayName: "other", components: ["acme/model", "acme/encoder"].map {
            MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: ["config.json"])
        }, sizeEstimateGB: 0)

        QuietDownloadManager(modelsRoot: root).deleteBundle(other, models: installed())

        XCTAssertFalse(exists("acme/model"))
        XCTAssertTrue(exists("acme/encoder"))
    }

    func testDeletingTheRowThroughASymlinkedModelsFolderRemovesEveryPart() throws {
        let base: String = root
        try FileManager.default.createDirectory(atPath: base + "/real", withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: base + "/link", withDestinationPath: base + "/real")
        root = base + "/link"
        defer { root = base }
        for repo in [asr, aligner, diarizer] { try install(repo) }

        XCTAssertEqual(QuietDownloadManager(modelsRoot: root).bundleDeletion(bundle, models: installed()), [asr, aligner, diarizer])
    }

    func testDeletingTheRowKeepsTheAddOnsAnotherSpeechModelNeeds() throws {
        for repo in [asr, aligner, diarizer, "acme/big-asr"] { try install(repo) }
        let manager = QuietDownloadManager(modelsRoot: root)

        XCTAssertEqual(manager.bundleDeletion(bundle, models: installed()), [asr])
        manager.deleteBundle(bundle, models: installed())

        XCTAssertFalse(exists(asr))
        XCTAssertTrue(exists(aligner))
        XCTAssertTrue(exists(diarizer))
    }

    /// The model sits in a scan folder: nothing of the row is the app's to remove.
    func testTheRowDeletesNothingWhenItsModelIsNotInAnOwnedFolder() throws {
        for repo in [aligner, diarizer] { try install(repo) }
        let manager = QuietDownloadManager(modelsRoot: root)

        XCTAssertEqual(manager.bundleDeletion(bundle, models: installed()), [])
        manager.deleteBundle(bundle, models: installed())

        XCTAssertTrue(exists(aligner))
        XCTAssertTrue(exists(diarizer))
    }

    func testCancelStopsTheAddOnsAnotherSpeechModelIsFetching() async throws {
        serve(["acme/big-asr", aligner, diarizer], throttle: true)
        let manager = QuietDownloadManager(modelsRoot: root)
        let finished = expectation(description: "asr and add-ons")
        manager.start(repoId: "acme/big-asr") { finished.fulfill() }
        try await waitForTransfer(of: aligner)

        manager.cancelBundle(bundle)
        await fulfillment(of: [finished], timeout: 60)

        XCTAssertFalse(exists(aligner))
        XCTAssertFalse(exists(diarizer))
        XCTAssertTrue(exists("acme/big-asr"))
    }

    func testTheMediaCountIncludesTheRow() {
        XCTAssertEqual(ModelBrowserPane.mediaReadyCount { $0.id == bundle.id }, 1)
    }
}
