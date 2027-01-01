import XCTest
@testable import MLXCore

/// A drafter folder counts as installed only once its weights landed: config.json
/// arrives first, so an interrupted download must read as unfinished, not ready.
@MainActor
final class DrafterDownloadReadyTests: XCTestCase {
    private var tempRoot: String!
    private var modelsRoot: String!
    private var draftersRoot: String!

    private let separate = DrafterGem(kind: .dflash2, repo: "incoai/GLM-5.3-Flash-DFlash2", subfolder: nil, sizeGB: 2.34)
    private let pack = DrafterGem(kind: .packDrafter, repo: "ddalcu/Qwen3.8-27B-MLX-Serve-4bit", subfolder: "drafter", sizeGB: 3.85)

    override func setUpWithError() throws {
        tempRoot = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("mlx-serve-drafter-ready-tests-\(UUID().uuidString)")
        modelsRoot = (tempRoot as NSString).appendingPathComponent("models")
        draftersRoot = (tempRoot as NSString).appendingPathComponent("drafters")
        for dir in [modelsRoot!, draftersRoot!] {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        }
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: tempRoot)
    }

    private func write(_ dir: String, files: [String]) throws {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        for name in files {
            try Data("{}".utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
    }

    private func packModelDir() -> String {
        DownloadManager.newLayoutDir(rootDir: modelsRoot, repoId: pack.repo)
    }

    func testAFinishedGemFolderIsReady() throws {
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)

        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model.safetensors"])
        XCTAssertEqual(manager.gemPath(separate, modelDir: modelsRoot), dir)
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot))

        let packDir = (packModelDir() as NSString).appendingPathComponent(pack.subfolder ?? "")
        try write(packDir, files: ["config.json", "model.safetensors"])
        XCTAssertEqual(manager.gemPath(pack, modelDir: packModelDir()), packDir)
        XCTAssertFalse(manager.gemUnfinished(pack, modelDir: packModelDir()))
    }

    func testAnUnfinishedSeparateRepoGemIsNotReady() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model.safetensors.partial", "model.safetensors.partial.parts"])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
        XCTAssertTrue(manager.gemUnfinished(separate, modelDir: modelsRoot))
    }

    func testAnUnfinishedPackSubfolderGemIsNotReady() throws {
        let modelDir = (modelsRoot as NSString).appendingPathComponent("pack-model")
        let dir = (modelDir as NSString).appendingPathComponent(pack.subfolder ?? "")
        try write(dir, files: ["config.json", "model.safetensors.partial", "model.safetensors.partial.parts"])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(pack, modelDir: modelDir))
        XCTAssertTrue(manager.gemUnfinished(pack, modelDir: modelDir))
    }

    func testConfigAloneIsNotReady() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json"])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot),
                       "no .partial to resume: the menu keeps the normal download label")
    }

    func testAMissingShardIsNotReadyAndNotUnfinished() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        let index = #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        try write(dir, files: ["config.json", "model-00001-of-00002.safetensors"])
        try Data(index.utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors.index.json")))
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot))
        let label = SpeculationSocketRow.menuLabel(separate, onDisk: false, fits: true,
                                                   unfinished: manager.gemUnfinished(separate, modelDir: modelsRoot))
        XCTAssertTrue(label.contains("(download "), label)
    }

    /// The index naming the parts lands LAST, so between the first shard and the
    /// index the numbered names are the only count there is.
    func testANumberedShardSetWithoutItsIndexIsNotReadyUntilEveryPartLands() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model-00001-of-00003.safetensors"])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot))

        try write(dir, files: ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"])
        XCTAssertEqual(manager.gemPath(separate, modelDir: modelsRoot), dir)
    }

    /// A quit between the rename and the sidecar's removal leaves a finished file
    /// beside its `.partial.parts`: the folder reads as undone, so the resume must
    /// be offered and the retry must clear the marker after checking the size.
    func testAStaleChunkSidecarWithNoPartialIsStillOfferedAsResume() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model.safetensors", "model.safetensors.partial.parts"])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
        XCTAssertTrue(manager.gemUnfinished(separate, modelDir: modelsRoot))
    }

    /// Shards whose names declare different totals are not one set: a mixed
    /// 1-of-2, 2-of-3, 3-of-3 folder must not read as ready.
    func testShardsWithInconsistentTotalsAreNotReady() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: [
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ])
        let manager = DownloadManager(modelsRoot: modelsRoot, draftersRoot: draftersRoot)
        XCTAssertEqual(DownloadManager.missingNumberedShards(inDir: dir), true)
        XCTAssertFalse(DownloadManager.gemFolderReady(dir))
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot))
    }

    func testDownloadedGemReposSkipsAnUnfinishedOne() throws {
        let finished = "z-lab/Qwen3.8-27B-DFlash2"
        try write(DownloadManager.gemDir(repo: separate.repo, root: draftersRoot),
                  files: ["config.json", "model.safetensors.partial", "model.safetensors.partial.parts"])
        try write(DownloadManager.gemDir(repo: finished, root: draftersRoot),
                  files: ["config.json", "model.safetensors"])
        XCTAssertEqual(DownloadManager.downloadedGemRepos(draftersRoot: draftersRoot), [finished])
    }
}
