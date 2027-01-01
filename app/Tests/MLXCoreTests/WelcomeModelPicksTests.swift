import XCTest
@testable import MLXCore

/// The welcome screen, the starter card and the chat sheet all read `RecommendedModelPick.picks(for:)`.
final class WelcomeModelPicksTests: XCTestCase {
    /// A Mac of `total` GB giving models `usable` GB (3/4 of RAM unless said).
    private func mac(_ total: Double, usable: Double? = nil) -> SystemMemoryInfo {
        let gib = 1_073_741_824.0
        return SystemMemoryInfo(totalBytes: UInt64(total * gib), usableBytes: UInt64((usable ?? total * 3 / 4) * gib))
    }

    private func ids(_ memory: SystemMemoryInfo) -> [String] {
        WelcomeModelPicks.forMemory(memory).map(\.pick.repoId)
    }

    func testEachMacSizeIsOfferedItsList() {
        let lfm = ["LiquidAI/LFM3-1.7B-MLX-8bit", "LiquidAI/LFM3-Omni-2B-MLX-8bit"]
        let bonsai = "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit"
        let mimo = "ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"
        let qwen4Stq = "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw"
        let qwen4Eight = "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"
        let nanoStq = "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw"
        let nano = "ddalcu/NemoChonk-Nano-95B-A7B-Preview-MLX-Serve-MXFP4-8bit"
        let muse = "meta-models/Muse-Glimmer-1.5-30B-INT4"
        let inkling = "ddalcu/Inkling-2-Mini-MLX-8bit"
        let hy225 = "beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw"
        let hy4 = "beamster/Hy4.1-Flash-Sushi-STQ"
        let dsStq = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
        let dsIq = "ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-iQ-MLX-3.0bpw"
        let lossless = "ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless"
        XCTAssertEqual(ids(mac(8)), lfm)
        XCTAssertEqual(ids(mac(16, usable: 11.9)), [bonsai, mimo], "Qwen4 STQ needs 13 GB")
        XCTAssertEqual(ids(mac(24, usable: 16)), [qwen4Stq, bonsai, mimo])
        // A stock 32 GB Mac can hold neither Nano resident (26.1 GB) nor Inkling (23.6 GB).
        XCTAssertEqual(ids(mac(32, usable: 21.3)), [qwen4Stq, bonsai, mimo], "steps down a band")
        XCTAssertEqual(ids(mac(36, usable: 28.1)), [nanoStq, muse, inkling])
        XCTAssertEqual(ids(mac(48)), [nanoStq, muse, inkling], "52 GB and 41 GB do not fit 36")
        XCTAssertEqual(ids(mac(64)), [qwen4Eight, hy225])
        XCTAssertEqual(ids(mac(96)), [nano, qwen4Eight])
        XCTAssertEqual(ids(mac(96, usable: 96 * 0.84)), [nano, qwen4Eight, hy4])
        XCTAssertEqual(ids(mac(128, usable: 107.5)), [nano, qwen4Eight, hy4])
        XCTAssertEqual(ids(mac(256)), [dsStq], "iQ-MLX 3.0 needs 215 GB of the default 192")
        XCTAssertEqual(ids(mac(256, usable: 240)), [dsStq, dsIq])
        XCTAssertEqual(ids(mac(512)), [lossless])
    }

    func testTheStarterPickIsTheFirstRowAndAlwaysFits() {
        for total: Double in [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
            do {
                let memory = mac(total)
                let starter = RecommendedModelPick.starterPick(memory: memory)
                XCTAssertEqual(WelcomeModelPicks.forMemory(memory).first?.pick, starter, "\(total) GB")
                XCTAssertTrue(starter.meetsSystemRequirements(memory: memory), "\(starter.id) on \(total) GB")
            }
        }
    }

    /// One list drives every surface: whatever a Mac can be offered is a row of the Recommended pane.
    func testEveryOfferedPickIsARowOfTheRecommendedTable() {
        let rows = Set((RecommendedModelPick.liquidCatalog + RecommendedModelPick.qwenCatalog
            + RecommendedModelPick.museCatalog + RecommendedModelPick.inklingCatalog
            + RecommendedModelPick.largestCatalog).map(\.repoId))
        XCTAssertEqual(Set(RecommendedModelPick.tiers.flatMap(\.picks).map(\.repoId)), rows)
    }

    func testEveryPickHasAOneLineStrength() {
        for p in WelcomeModelPicks.forMemory(mac(24)) + WelcomeModelPicks.forMemory(mac(256)) {
            XCTAssertFalse(p.strength.isEmpty)
            XCTAssertFalse(p.strength.contains("\n"), "strength must be a single short line")
        }
    }
}
