import XCTest
@testable import MLXCore

/// Mistral's own NemoChonk release (`params.json` + `tekken.json` + `consolidated-*.safetensors`, no config.json)
/// downloads, reads as a model on disk, and is offered in the Recommended pane, since search never lists it.
final class NemoChonkReleaseTests: XCTestCase {

    private func dir(params: String) throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("nemochonk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        try params.write(to: d.appendingPathComponent("params.json"), atomically: true, encoding: .utf8)
        return d
    }

    func testTheReleaseReadsAsAModelOnDisk() throws {
        let d = try dir(params: #"{"dim": 3072, "hybrid_layer_pattern": "M-M*E", "gdp": {"n_qk_heads": 24}}"#)
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertEqual(DownloadManager.markerModelType(inDir: d.path), "mistral_large5")
        XCTAssertTrue(DownloadManager.holdsWeightLayout(d.path))
    }

    func testAnotherMistralParamsFileIsNotClaimed() throws {
        let d = try dir(params: #"{"dim": 4096, "n_layers": 32, "hybrid_layer_pattern": "M-M*E"}"#)
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertNil(DownloadManager.markerModelType(inDir: d.path))
        XCTAssertFalse(DownloadManager.holdsWeightLayout(d.path))
    }

    func testTheDownloadFetchesTheConsolidatedLayout() {
        let paths = ["params.json", "tekken.json", "consolidated.safetensors.index.json",
                     "consolidated-00001-of-00004.safetensors", "README.md", "LICENSE.md"]
        let picked = DownloadManager.selectNeededFiles(from: paths.map { ["path": $0, "type": "file", "size": 1] })
        XCTAssertEqual(Set(picked.map(\.0)), ["params.json", "tekken.json", "consolidated.safetensors.index.json",
                                             "consolidated-00001-of-00004.safetensors"])
    }

    func testThePickIsMistralsReleaseForA96GBMac() {
        let p = RecommendedModelPick.nemochonkNano
        XCTAssertEqual(p.repoId, "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        XCTAssertEqual(p.quantLabel, "FP8 + MXFP4")
        XCTAssertTrue(supportedModelTypes.contains("mistral_large5"))
        let mac = { (gb: Double) in
            SystemMemoryInfo(totalBytes: UInt64(gb * 1_073_741_824), usableBytes: UInt64(gb * 0.84 * 1_073_741_824))
        }
        XCTAssertTrue(p.meetsSystemRequirements(memory: mac(96)))
        XCTAssertFalse(p.meetsSystemRequirements(memory: mac(64)))
    }
}
