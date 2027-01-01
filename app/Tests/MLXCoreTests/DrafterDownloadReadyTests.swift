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
        let manager = DownloadManager(modelsRoot: modelsRoot)

        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model.safetensors"])
        XCTAssertEqual(manager.gemPath(separate, modelDir: modelsRoot, draftersRoot: draftersRoot), dir)
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))

        let packDir = (packModelDir() as NSString).appendingPathComponent(pack.subfolder ?? "")
        try write(packDir, files: ["config.json", "model.safetensors"])
        XCTAssertEqual(manager.gemPath(pack, modelDir: packModelDir(), draftersRoot: draftersRoot), packDir)
        XCTAssertFalse(manager.gemUnfinished(pack, modelDir: packModelDir(), draftersRoot: draftersRoot))
    }

    func testAnUnfinishedSeparateRepoGemIsNotReady() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json", "model.safetensors.partial", "model.safetensors.partial.parts"])
        let manager = DownloadManager(modelsRoot: modelsRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
        XCTAssertTrue(manager.gemUnfinished(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
    }

    func testAnUnfinishedPackSubfolderGemIsNotReady() throws {
        let modelDir = (modelsRoot as NSString).appendingPathComponent("pack-model")
        let dir = (modelDir as NSString).appendingPathComponent(pack.subfolder ?? "")
        try write(dir, files: ["config.json", "model.safetensors.partial", "model.safetensors.partial.parts"])
        let manager = DownloadManager(modelsRoot: modelsRoot)
        XCTAssertNil(manager.gemPath(pack, modelDir: modelDir, draftersRoot: draftersRoot))
        XCTAssertTrue(manager.gemUnfinished(pack, modelDir: modelDir, draftersRoot: draftersRoot))
    }

    func testConfigAloneIsNotReady() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        try write(dir, files: ["config.json"])
        let manager = DownloadManager(modelsRoot: modelsRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot, draftersRoot: draftersRoot),
                       "no .partial to resume: the menu keeps the normal download label")
    }

    func testAMissingShardIsNotReadyAndNotUnfinished() throws {
        let dir = DownloadManager.gemDir(repo: separate.repo, root: draftersRoot)
        let index = #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        try write(dir, files: ["config.json", "model-00001-of-00002.safetensors"])
        try Data(index.utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors.index.json")))
        let manager = DownloadManager(modelsRoot: modelsRoot)
        XCTAssertNil(manager.gemPath(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
        XCTAssertFalse(manager.gemUnfinished(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
        let label = SpeculationSocketRow.menuLabel(separate, onDisk: false, fits: true,
                                                   unfinished: manager.gemUnfinished(separate, modelDir: modelsRoot, draftersRoot: draftersRoot))
        XCTAssertTrue(label.contains("(download "), label)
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
