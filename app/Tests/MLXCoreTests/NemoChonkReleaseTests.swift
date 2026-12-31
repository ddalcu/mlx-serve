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
                     "consolidated-00001-of-00004.safetensors", "README.md", "LICENSE.md",
                     ".mistral5-stq", ".gitattributes"]
        let picked = DownloadManager.selectNeededFiles(from: paths.map { ["path": $0, "type": "file", "size": 1] })
        XCTAssertEqual(Set(picked.map(\.0)), ["params.json", "tekken.json", "consolidated.safetensors.index.json",
                                             "consolidated-00001-of-00004.safetensors", ".mistral5-stq"])
    }

    /// Sushi's Mistral 5 pack has no config.json either: its `sushi_mistral5_pack` block says whose it is.
    func testASushiPackWithoutConfigJsonReadsAsSushis() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("sushi-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let raw = #"{"hybrid_layer_pattern": "M-M*E", "gdp": {}}"#
        let packed = #"{"hybrid_layer_pattern": "M-M*E", "gdp": {}, "sushi_mistral5_pack": {"format": "mistral5_stq_v1"}}"#
        for (name, params) in [("Raw", raw), ("Packed", packed)] {
            let d = root.appendingPathComponent("org/\(name)")
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try params.write(to: d.appendingPathComponent("params.json"), atomically: true, encoding: .utf8)
        }
        let stq = DownloadManager.mlxServeModels(inRoots: [root.path]).filter(\.isStq)
        XCTAssertEqual(stq.map { ($0.path as NSString).lastPathComponent }, ["Packed"])
    }

    func testTheNanoPicksAreOfferedWhereTheyFit() {
        XCTAssertEqual(RecommendedModelPick.nemochonkNanoStq.quantLabel, "Sushi-STQ 2 bpw")
        XCTAssertTrue(supportedModelTypes.contains("mistral_large5"))
        let mac = { (gb: Double) in
            SystemMemoryInfo(totalBytes: UInt64(gb * 1_073_741_824), usableBytes: UInt64(gb * 0.75 * 1_073_741_824))
        }
        XCTAssertTrue(RecommendedModelPick.nemochonkNanoStq.meetsSystemRequirements(memory: mac(36)))
        XCTAssertFalse(RecommendedModelPick.nemochonkNanoStq.meetsSystemRequirements(memory: mac(32)))
        XCTAssertTrue(RecommendedModelPick.nemochonkNanoMxfp4.meetsSystemRequirements(memory: mac(96)))
        XCTAssertFalse(RecommendedModelPick.nemochonkNanoMxfp4.meetsSystemRequirements(memory: mac(64)))
    }
}
