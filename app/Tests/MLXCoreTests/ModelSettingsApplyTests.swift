import XCTest
@testable import MLXCore

/// Bar: the startup model restarts the server (a hot reload re-bills it under
/// `--max-resident-mem` and 503s); other resident models hot-reload; nothing
/// resident = save only.
final class ModelSettingsApplyTests: XCTestCase {
    func testQwen4PrefillDiscovery() {
        let text = ["hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256, "num_experts_per_tok": 8,
                    "full_attention_interval": 4, "num_key_value_heads": 2, "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512]
        var config: [String: Any] = ["model_type": "qwen4_moe", "text_config": text, "quantization": ["mode": "affine", "bits": 4]]
        XCTAssertTrue(Qwen4Prefill.supports(config))
        config["quantization"] = ["mode": "mxfp4"]
        XCTAssertFalse(Qwen4Prefill.supports(config))
        config["quantization"] = ["bits": 8]
        XCTAssertTrue(Qwen4Prefill.supports(config))
        config["quantization_config"] = ["quant_method": "modelopt"]
        XCTAssertFalse(Qwen4Prefill.supports(config))
        config.removeValue(forKey: "quantization_config")
        config["expert_quant"] = ["format": "external"]
        XCTAssertFalse(Qwen4Prefill.supports(config))
        config.removeValue(forKey: "expert_quant")
        config["text_config"] = text.merging(["linear_num_value_heads": 16]) { _, new in new }
        XCTAssertFalse(Qwen4Prefill.supports(config))
        config["text_config"] = ["num_experts": 256, "hidden_size": 2560]
        XCTAssertFalse(Qwen4Prefill.supports(config))
    }

    func testQwen4PrefillModes() {
        let memory = SystemMemoryInfo(totalBytes: 96 << 30, usableBytes: 80 << 30)
        XCTAssertTrue(Qwen4Prefill.linears.fits(modelBytes: 35 << 30, memory: memory, capGB: 45))
        XCTAssertFalse(Qwen4Prefill.experts.fits(modelBytes: 35 << 30, memory: memory, capGB: 45))
        XCTAssertTrue(Qwen4Prefill.experts.fits(modelBytes: 35 << 30, memory: memory, capGB: 0))
        XCTAssertFalse(Qwen4Prefill.experts.fits(modelBytes: 60 << 30, memory: memory, capGB: 0))
        XCTAssertTrue(Qwen4Prefill.off.fits(modelBytes: 60 << 30, memory: memory, capGB: 45))
        let live = APIClient.parseModelInfo(["id": "a", "loaded": true, "meta": ["qwen4_w8a8": "off"]])
        XCTAssertEqual(live.qwen4Prefill, .off)
        XCTAssertNil(APIClient.parseModelInfo(["id": "a"]).qwen4Prefill)
        XCTAssertTrue(Qwen4Prefill.off.status(requested: .experts).contains("Exact"))
    }

    /// Bar: an STQ pack on Sushi shows no MLX-only row, whether the server reports its engine or only the disk knows.
    func testSushiHidesMlxRows() {
        XCTAssertTrue(ModelSettingsApply.mlxRows(isGguf: false, engine: .mlx, isStq: false))
        XCTAssertFalse(ModelSettingsApply.mlxRows(isGguf: false, engine: .sushi, isStq: true))
        XCTAssertFalse(ModelSettingsApply.mlxRows(isGguf: false, engine: nil, isStq: true))
        XCTAssertTrue(ModelSettingsApply.mlxRows(isGguf: false, engine: nil, isStq: false))
        XCTAssertFalse(ModelSettingsApply.mlxRows(isGguf: true, engine: nil, isStq: false))
    }

    func testStqPackParsesFromConfig() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfg = dir.appendingPathComponent("config.json")
        try #"{"model_type":"deepseek_v41","expert_quant":{"format":"stq","k":3.5}}"#.write(to: cfg, atomically: true, encoding: .utf8)
        XCTAssertTrue(DownloadManager.parseConfigMetadata(atPath: cfg.path).isStq)
        try #"{"model_type":"deepseek_v41","quantization":{"bits":4}}"#.write(to: cfg, atomically: true, encoding: .utf8)
        XCTAssertFalse(DownloadManager.parseConfigMetadata(atPath: cfg.path).isStq)
    }

    func testStartupModelRestarts() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: true, isStartupModel: true), .restart)
    }
    func testOtherResidentModelReloads() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: true, isStartupModel: false), .reload)
    }
    func testNotResidentSavesOnly() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: false, isStartupModel: true), .saveOnly)
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: false, loaded: true, isStartupModel: true), .saveOnly)
    }
}

final class ModelSettingsMtpRowsTests: XCTestCase {
    func testNoHeadHidesBoth() {
        let r = ModelSettingsApply.mtpRows(available: false, mtp: true)
        XCTAssertFalse(r.mtp); XCTAssertFalse(r.acceptance)
    }
    func testHeadShowsAcceptanceUnlessOff() {
        XCTAssertTrue(ModelSettingsApply.mtpRows(available: true, mtp: nil).acceptance)
        XCTAssertFalse(ModelSettingsApply.mtpRows(available: true, mtp: false).acceptance)
    }
    func testOlderServerShowsBoth() {
        let r = ModelSettingsApply.mtpRows(available: nil, mtp: nil)
        XCTAssertTrue(r.mtp); XCTAssertTrue(r.acceptance)
    }
    /// The server forces exact MTP acceptance while a DFlash drafter is bound.
    func testADflashSocketHidesAcceptance() {
        XCTAssertFalse(ModelSettingsApply.mtpRows(available: true, mtp: nil, dflash: true).acceptance)
        let dflash2 = DrafterGem(kind: .dflash2, repo: "z-lab/x", subfolder: nil, sizeGB: 1)
        let mtp = DrafterGem(kind: .mtp, repo: "", subfolder: nil, sizeGB: 0)
        XCTAssertTrue(DrafterSocket.gem(dflash2).bindsDflash(localDrafter: false))
        XCTAssertFalse(DrafterSocket.gem(mtp).bindsDflash(localDrafter: true))
        XCTAssertTrue(DrafterSocket.automatic.bindsDflash(localDrafter: true), "auto loads the pack's drafter/")
        XCTAssertFalse(DrafterSocket.automatic.bindsDflash(localDrafter: false))
        XCTAssertFalse(DrafterSocket.empty.bindsDflash(localDrafter: true))
    }
}

/// The engine picker offers what the server's row lists (`engines`), never a list of its own.
final class ModelSettingsEngineRowTests: XCTestCase {
    func testThePickerOffersAutomaticAndTheRowsEngines() {
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "ane"], stored: nil), ["", "mlx", "ane"])
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx", "splash"], stored: nil), ["", "mlx", "splash"])
        XCTAssertEqual(ModelSettingsApply.engineLabel("splash"), "Splash (Metal 4)")
        XCTAssertFalse(ModelSettingsApply.mlxRows(isGguf: false, engine: .splash, isStq: false))
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx"], stored: nil), [], "one engine is no choice")
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: [], stored: nil), [], "an older server lists none")
        XCTAssertEqual(ModelSettingsApply.engineChoices(engines: ["mlx"], stored: "ane"), ["", "mlx", "ane"],
                       "a stored choice the server no longer lists stays visible, so it can be reset")
    }

    func testTheRowOfAModelIsTheOneItsPathEndsIn() {
        let rows = [ModelInfo(name: "org/a", quantBits: 4, layers: 1, hiddenSize: 1, vocabSize: 1,
                              contextLength: 1, modelMaxTokens: 1, engines: ["mlx", "ane"])]
        XCTAssertEqual(ModelSettingsApply.row(for: "/models/org/a", in: rows)?.engines, ["mlx", "ane"])
        XCTAssertNil(ModelSettingsApply.row(for: "/models/org/b", in: rows))
        XCTAssertEqual(ModelSettingsApply.row(for: "/tmp/renamed-target", name: "org/a", in: rows)?.engines, ["mlx", "ane"],
                       "a symlinked model whose target folder has another name still binds to its server row")
    }
}

/// Mirrors the server's `mtp.dirAdvertisesMtp`: sidecar file, index marker, or qwen4's own head.
final class LocalMtpHeadProbeTests: XCTestCase {
    private func dir(_ name: String) throws -> String {
        let d = NSTemporaryDirectory() + "mtp-probe-\(UUID().uuidString)/\(name)"
        try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
        return d
    }
    func testNoHead() throws {
        let d = try dir("plain")
        try "{}".write(toFile: d + "/config.json", atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.layers.0.mlp.up_proj.weight":"a.safetensors"}}"#
            .write(toFile: d + "/model.safetensors.index.json", atomically: true, encoding: .utf8)
        XCTAssertFalse(DownloadManager.dirHasMtpHead(atDir: d))
    }
    func testSidecarFile() throws {
        let d = try dir("sidecar")
        try FileManager.default.createDirectory(atPath: d + "/mtp", withIntermediateDirectories: true)
        try Data([1]).write(to: URL(fileURLWithPath: d + "/mtp/weights.safetensors"))
        XCTAssertTrue(DownloadManager.dirHasMtpHead(atDir: d))
    }
    func testIndexMarkers() throws {
        for key in ["language_model.mtp.fc.weight", "mtp.eh_proj.weight", "language_model.mtp.fc_hidden.weight", "mtp.fc_hidden.weight"] {
            let d = try dir("idx")
            try #"{"weight_map":{"\#(key)":"a.safetensors"}}"#
                .write(toFile: d + "/model.safetensors.index.json", atomically: true, encoding: .utf8)
            XCTAssertTrue(DownloadManager.dirHasMtpHead(atDir: d), key)
        }
    }
}
