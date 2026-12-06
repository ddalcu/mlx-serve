import XCTest
@testable import MLXCore

/// A decision pack an outside plugin serves (StartLux: `decision_config.json` beside a qwen3_5 config.json) names only
/// its trunk on disk; the server's row for it is what says `decisions`.
final class OutsideDecisionPackTests: XCTestCase {

    private func scanQwenTrunkPack() throws -> (root: String, model: LocalModel) {
        let fm = FileManager.default
        let root = NSTemporaryDirectory() + "outside-decision-\(UUID().uuidString)"
        let dir = (root as NSString).appendingPathComponent("startlux-models/StartLux-Decision-9B-Instant")
        try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        for (name, body) in ["config.json": #"{"model_type": "qwen3_5"}"#, "decision_config.json": "{}", "tokenizer.json": "{}"] {
            fm.createFile(atPath: (dir as NSString).appendingPathComponent(name), contents: Data(body.utf8))
        }
        fm.createFile(atPath: (dir as NSString).appendingPathComponent("model.safetensors"),
                      contents: Data(count: Int(DownloadManager.minimumWeightBytes) + 1))
        let models = DownloadManager.makeLocalModels(
            atDir: dir, displayName: "startlux-models/StartLux-Decision-9B-Instant",
            idKey: "startlux-models/StartLux-Decision-9B-Instant", source: .mlxServe)
        return (root, try XCTUnwrap(models.first))
    }

    func testTheServersDecisionsRowTurnsATrunkPackIntoADecisionPack() throws {
        let (root, scanned) = try scanQwenTrunkPack()
        defer { try? FileManager.default.removeItem(atPath: root) }
        XCTAssertTrue(scanned.isChatPickable, "on disk alone it is its qwen3_5 trunk")
        XCTAssertFalse(scanned.isDecisionPack)

        let row = APIClient.parseModelInfo(["id": "startlux-models/StartLux-Decision-9B-Instant", "modality": "decisions",
                                            "meta": ["architecture": "startlux"]])
        let marked = try XCTUnwrap(LocalModel.withServedModalities([scanned], rows: [row]).first)
        XCTAssertTrue(marked.isDecisionPack, "gets the Decisions Use button")
        XCTAssertFalse(marked.isChatPickable, "no chat picker offers it")

        let chatRow = APIClient.parseModelInfo(["id": "startlux-models/StartLux-Decision-9B-Instant",
                                                "meta": ["architecture": "qwen3_5"]])
        let chat = try XCTUnwrap(LocalModel.withServedModalities([scanned], rows: [chatRow]).first)
        XCTAssertTrue(chat.isChatPickable, "a row with no modality is a language model")
        XCTAssertFalse(chat.isDecisionPack)
    }
}
