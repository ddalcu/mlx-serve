import XCTest
@testable import MLXCore

/// Expert streaming in Model Settings: the row's bank, the `stream_experts` key the server reads, and the RAM split and
/// recommendation drawn from them. Numbers are DeepSeek-V4.1-Flash lossless (40 routed layers of 384 experts).
final class ExpertStreamingTests: XCTestCase {
    private let gib: UInt64 = 1_073_741_824
    private let bank = ExpertBank(experts: 384, rowBytes: 752_025_600, scratchBytes: 902_430_720)
    private let pack: UInt64 = 309_150_020_732

    private func plan(usableGiB: UInt64, totalGiB: UInt64 = 256) -> ExpertStreamPlan {
        ExpertStreamPlan(bank: bank, packBytes: pack,
                         memory: SystemMemoryInfo(totalBytes: totalGiB * gib, usableBytes: usableGiB * gib))
    }

    func testTheRowCarriesTheBankAndAnOlderRowNone() {
        let row = APIClient.parseModelInfo(["id": "ds", "stream_experts": ["experts": 384, "row_bytes": 752_025_600, "scratch_bytes": 902_430_720]])
        XCTAssertEqual(row.expertBank, bank)
        XCTAssertNil(APIClient.parseModelInfo(["id": "ds"]).expertBank)
        XCTAssertNil(APIClient.parseModelInfo(["id": "ds", "stream_experts": ["experts": 0, "row_bytes": 1, "scratch_bytes": 0]]).expertBank)
    }

    func testTheSettingIsRowsOrTrueAndOffRemovesTheKey() throws {
        XCTAssertEqual(ModelOverride(json: ["stream_experts": 96]).streamExperts, .rows(96))
        XCTAssertEqual(ModelOverride(json: ["stream_experts": true]).streamExperts, .quarter)
        for bad: Any in [false, 0, -4, "on"] { XCTAssertNil(ModelOverride(json: ["stream_experts": bad]).streamExperts) }
        XCTAssertEqual(StreamExperts.quarter.rows(of: 384), 96)
        XCTAssertEqual(StreamExperts.quarter.rows(of: 2), 1)
        XCTAssertEqual(StreamExperts.rows(500).rows(of: 384), 384)

        var o = ModelOverride()
        o.streamExperts = .rows(192)
        XCTAssertEqual(o.json["stream_experts"] as? Int, 192)
        XCTAssertTrue(o.hasSettings)
        XCTAssertTrue(o.changesLoad(from: ModelOverride()))
        XCTAssertEqual(ModelOverride(json: ["stream_experts": true]).json["stream_experts"] as? Bool, true)

        let path = NSTemporaryDirectory() + "model-settings-\(UUID().uuidString)/model-settings.json"
        var file = ModelSettingsFile()
        file.set(o, for: "/m/ds")
        try file.save(path: path)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/ds")?.streamExperts, .rows(192))
        o.streamExperts = nil
        file.set(o, for: "/m/ds")
        try file.save(path: path)
        XCTAssertNil(ModelSettingsFile.load(path: path).override(for: "/m/ds"), "off removes the key, and an empty entry with it")
    }

    func testResidentBytesAreTheTrunkPlusTheSlotRowsTheServerBills() {
        let p = plan(usableGiB: 240)
        XCTAssertEqual(p.trunkBytes, 20_372_190_332)
        XCTAssertEqual(p.residentBytes(rows: nil), pack)
        // The server's bill (`streamed.zig` slotBytes): rows x row + scratch beside the trunk. Measured wired:
        // 86.5 GB at 96 rows, 155.9 GB at 192; the rest is KV and working memory.
        XCTAssertEqual(p.residentBytes(rows: 96), 93_469_078_652)
        XCTAssertEqual(p.residentBytes(rows: 192), 165_663_536_252)
        XCTAssertEqual(p.residentBytes(rows: 192), p.trunkBytes + p.expertRamBytes(rows: 192))
        XCTAssertEqual(p.ssdBytes(rows: 192), 144_388_915_200)
        XCTAssertEqual(p.ssdBytes(rows: nil), 0)
        XCTAssertEqual(p.expertRamBytes(rows: nil) + p.trunkBytes, pack)
    }

    func testTheRecommendationIsTheMostRowsThatLeaveTheContextBand() {
        // 240 GB GPU limit: 85% of it is 204 GB, which holds 262 rows beside the trunk and the scratch.
        let p = plan(usableGiB: 240)
        XCTAssertEqual(p.advice, .rows(262))
        XCTAssertEqual(p.fit(rows: 262), .comfortable)
        XCTAssertNotEqual(p.fit(rows: 263), .comfortable)
        XCTAssertEqual(p.fit(rows: nil), .exceeds)
        XCTAssertEqual(p.advice.setting, .rows(262))
        XCTAssertEqual(p.adviceLine, "Recommended: 262 of 384 experts per layer in RAM, 203.3 GB of the 240 GB GPU limit.")

        // The whole pack fits comfortably: load it whole.
        let big = plan(usableGiB: 464, totalGiB: 512)
        XCTAssertEqual(big.advice, .off)
        XCTAssertNil(big.advice.setting)
        XCTAssertEqual(big.adviceLine, "Recommended: Off. The whole model (287.9 GB) fits in the 464 GB GPU limit.")

        // Not even the trunk fits.
        let small = plan(usableGiB: 16, totalGiB: 24)
        XCTAssertEqual(small.advice, .tooLarge)
        XCTAssertNil(small.advice.setting)
        XCTAssertEqual(small.adviceLine, "Too large for this Mac: the model without its experts needs 19.8 GB of the 16 GB GPU limit.")
    }

    func testTurningStreamingOnStartsAtTheRecommendation() {
        XCTAssertEqual(plan(usableGiB: 240).startRows, 262)
        // Nothing to recommend: the server's own default for `true`, a quarter of the experts.
        XCTAssertEqual(plan(usableGiB: 464, totalGiB: 512).startRows, 96)
        XCTAssertEqual(plan(usableGiB: 16, totalGiB: 24).startRows, 96)
    }
}
