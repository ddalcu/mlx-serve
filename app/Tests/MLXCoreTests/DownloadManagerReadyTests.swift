import SwiftUI
import XCTest
@testable import MLXCore

/// `DownloadManager.isReady`: the gate between a Download button and "Use" in Recommended / Discover.
@MainActor
final class DownloadManagerReadyTests: XCTestCase {
    private var tempRoot: String!
    private let repoId = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"

    override func setUpWithError() throws {
        tempRoot = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("mlx-serve-ready-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: tempRoot)
    }

    /// A complete 1-shard checkpoint: config.json, a valid shard index, its
    /// shard, plus the extra tokenizer files under test.
    private func writePack(extraFiles: [String]) throws {
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        let fm = FileManager.default
        try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))
        try Data("{\"weight_map\":{\"w\":\"model-00001-of-00001.safetensors\"}}".utf8).write(
            to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors.index.json")))
        try Data(repeating: 1, count: 32).write(
            to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model-00001-of-00001.safetensors")))
        for name in extraFiles {
            try Data("{}".utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
    }

    func testQwen4TiktokenPackIsReady() throws {
        try writePack(extraFiles: ["tiktoken.model", "tokenizer_config.json"])
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertTrue(manager.isReady(repoId),
                      "a Qwen4 pack with tiktoken.model + tokenizer_config.json is downloaded")
    }

    func testTiktokenModelWithoutTokenizerConfigIsNotReady() throws {
        try writePack(extraFiles: ["tiktoken.model"])
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertFalse(manager.isReady(repoId),
                       "the server's tiktoken loader needs tokenizer_config.json for its split regex and specials")
    }

    func testHuggingFaceTokenizerJSONIsStillReady() throws {
        try writePack(extraFiles: ["tokenizer.json"])
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertTrue(manager.isReady(repoId))
    }

    func testSentencePieceTokenizerModelIsStillReady() throws {
        try writePack(extraFiles: ["tokenizer.model"])
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertTrue(manager.isReady(repoId))
    }

    func testPackWithoutAnyTokenizerIsNotReady() throws {
        try writePack(extraFiles: [])
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertFalse(manager.isReady(repoId))
    }

    /// Model rows ask from their `body`: the answer is held between redraws, and any download event drops it.
    func testTheAnswerIsHeldUntilADownloadMoves() throws {
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertFalse(manager.isReady(repoId))
        try writePack(extraFiles: ["tokenizer.json"])
        XCTAssertFalse(manager.isReady(repoId), "a redraw must not read the disk again")
        manager.downloads[repoId] = DownloadManager.DownloadState(status: .downloading)
        XCTAssertTrue(manager.isReady(repoId), "a starting download reads again")
        try FileManager.default.removeItem(atPath: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId))
        manager.downloads[repoId]?.progress = 0.5
        XCTAssertTrue(manager.isReady(repoId), "a progress tick keeps the answer")
        manager.downloads[repoId]?.status = .completed
        XCTAssertFalse(manager.isReady(repoId), "a finished download must show at once")
    }

    func testDiscoverRequiresCompleteDrama3Weights() throws {
        let repo = "other/narrator"
        var model = HFModel(id: repo, downloads: 1, likes: 1, lastModified: nil,
                            tags: ["mlx"], safetensors: nil, pipelineTag: "text-to-speech")
        model.config = HFConfigMeta(modelType: "fish_drama3")
        model.mediaStructureVerified = true
        let manager = DownloadManager(modelsRoot: tempRoot)
        let preset = AudioModelPreset.drama3.asCustom(id: repo)
        let pane = MediaModelChooser.pane(
            all: AudioModelPreset.all, onThisMac: [preset], capability: "speech",
            selected: .constant(preset), lanModel: .constant(nil),
            capabilityOf: { _ in "" }, resolveCustom: { _ in nil }, bundleOf: { $0.bundle },
            downloads: manager, onDownloadFinished: {}, persist: {})
        XCTAssertTrue(pane.isDownloaded(preset), "A server-discovered external pack is available")
        manager.downloads = [:]  // Invalidate the external lookup before creating a managed pack.
        let dir = URL(fileURLWithPath: DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repo))
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"fish_drama3"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
        let weight = Data(repeating: 1, count: 1_100_000)
        try weight.write(to: dir.appendingPathComponent("codec.safetensors"))
        try weight.write(to: dir.appendingPathComponent("model-00001-of-00002.safetensors"))
        XCTAssertFalse(manager.isReady(model))
        XCTAssertFalse(pane.isDownloaded(preset))
        manager.downloads[repo] = DownloadManager.DownloadState(status: .downloading)
        let last = dir.appendingPathComponent("model-00002-of-00002.safetensors")
        try Data().write(to: last)
        XCTAssertFalse(manager.isReady(model))
        try weight.write(to: last)
        manager.downloads[repo]?.status = .completed
        XCTAssertTrue(manager.isReady(model))
        XCTAssertTrue(pane.isDownloaded(preset))
    }

    func testADeletedQuantShowsAtOnce() throws {
        let dir = DownloadManager.newLayoutDir(rootDir: tempRoot, repoId: repoId)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let quant = (dir as NSString).appendingPathComponent("model-Q4_K_M.gguf")
        try Data(repeating: 1, count: 1_000_000).write(to: URL(fileURLWithPath: quant))
        let manager = DownloadManager(modelsRoot: tempRoot)
        XCTAssertTrue(manager.isReady(repoId))
        XCTAssertTrue(manager.removeGgufQuant(at: quant))
        XCTAssertFalse(manager.isReady(repoId), "the on-disk count must not keep a deleted quant")
    }
}
