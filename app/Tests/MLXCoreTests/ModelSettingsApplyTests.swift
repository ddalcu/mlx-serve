import XCTest
@testable import MLXCore

/// Bar: the startup model restarts the server (a hot reload re-bills it under
/// `--max-resident-mem` and 503s); other resident models hot-reload; nothing
/// resident = save only.
final class ModelSettingsApplyTests: XCTestCase {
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

/// The Loops section of the per-model sheet (story qwen4-loop-ui): the gate that shows the
/// section, the enablement of the depth/ω/ref rows, the reason row, ω validation, the ref
/// picker's values and the `loopcd` object's shape. Each test names the control it governs.
final class ModelSettingsLoopTests: XCTestCase {
    private func dir(_ name: String) throws -> String {
        let d = NSTemporaryDirectory() + "loop-probe-\(name)-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
        return d
    }

    // MARK: the section's gate

    func testLoopGateShowsTheSectionWhenTheRowAdvertisesTheLoopAdapter() {
        XCTAssertTrue(ModelSettingsApply.loopGate(capabilities: ["chat", "loop_adapter"], modelType: nil))
    }

    func testLoopGateFallsBackToModelTypeForRowsWithoutTheCapability() {
        XCTAssertTrue(ModelSettingsApply.loopGate(capabilities: ["chat"], modelType: "qwen4_exp"))
        XCTAssertTrue(ModelSettingsApply.loopGate(capabilities: [], modelType: "qwen4_moe_text"))
    }

    func testLoopGateHidesTheSectionForOtherModels() {
        XCTAssertFalse(ModelSettingsApply.loopGate(capabilities: ["chat"], modelType: "gemma4"))
        XCTAssertFalse(ModelSettingsApply.loopGate(capabilities: ["vision"], modelType: "inkling2_loop"),
                       "Inkling's LoopCD picker is a different route")
        XCTAssertFalse(ModelSettingsApply.loopGate(capabilities: [], modelType: nil),
                       "an older server and an unknown model show no Loops section")
    }

    // MARK: enablement of the depth / ω / ref rows

    func testDepthOmegaAndRefNeedTheSidecarOrACustomFolder() {
        XCTAssertFalse(ModelSettingsApply.loopControlsEnabled(sidecar: false, loopSetting: nil))
        XCTAssertFalse(ModelSettingsApply.loopControlsEnabled(sidecar: false, loopSetting: "off"))
        XCTAssertFalse(ModelSettingsApply.loopControlsEnabled(sidecar: false, loopSetting: "auto"),
                       "auto with no sidecar finds nothing to load")
        XCTAssertTrue(ModelSettingsApply.loopControlsEnabled(sidecar: true, loopSetting: nil))
        XCTAssertTrue(ModelSettingsApply.loopControlsEnabled(sidecar: false, loopSetting: "/packs/qwen4/loop"),
                      "a custom folder enables the rows; the server validates it at load")
        XCTAssertTrue(ModelSettingsApply.loopControlsEnabled(sidecar: false, loopSetting: "sidecar-2"))
    }

    // MARK: the effort-mapping toggle

    func testEffortMappingToggleFollowsTheRowsAndStaysOffWhenTheLoopIsOff() {
        XCTAssertFalse(ModelSettingsApply.loopEffortControlsEnabled(sidecar: true, loopSetting: "off"),
                       "an explicit Off disables effort mapping too")
        XCTAssertFalse(ModelSettingsApply.loopEffortControlsEnabled(sidecar: false, loopSetting: nil),
                       "no sidecar, no mapping")
        XCTAssertFalse(ModelSettingsApply.loopEffortControlsEnabled(sidecar: false, loopSetting: "auto"),
                       "auto with no sidecar finds nothing to load")
        XCTAssertTrue(ModelSettingsApply.loopEffortControlsEnabled(sidecar: true, loopSetting: nil))
        XCTAssertTrue(ModelSettingsApply.loopEffortControlsEnabled(sidecar: false, loopSetting: "/packs/qwen4/loop"),
                      "a custom folder enables it, like the depth row")
    }

    // MARK: the reason row

    func testReasonRowShowsOnlyWhenNeitherSidecarNorCustomFolderHolds() throws {
        XCTAssertNil(ModelSettingsApply.loopDisabledReason(sidecar: true, loopSetting: nil))
        XCTAssertNil(ModelSettingsApply.loopDisabledReason(sidecar: true, loopSetting: "off"))
        XCTAssertNil(ModelSettingsApply.loopDisabledReason(sidecar: false, loopSetting: "/packs/loop"))
        let reason = try XCTUnwrap(ModelSettingsApply.loopDisabledReason(sidecar: false, loopSetting: nil))
        XCTAssertTrue(reason.contains("loop/loop_adapter_mlx.json"), "the reason must say what to add: \(reason)")
        XCTAssertTrue(reason.contains("custom"), "the reason must offer the custom-folder route: \(reason)")
    }

    // MARK: the ω field

    func testOmegaBlankMeansUnsetZeroMeansOffAndAnythingElseBlocksTheSave() {
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit(""), .clear)
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit("   "), .clear)
        guard case .set(let zero) = ModelSettingsApply.loopOmegaEdit("0") else { return XCTFail("0 is a value: off") }
        XCTAssertEqual(zero, 0)
        guard case .set(let omega) = ModelSettingsApply.loopOmegaEdit("0.15") else { return XCTFail("0.15 must be a value") }
        XCTAssertEqual(omega, 0.15, accuracy: 1e-9)
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit("-1"), .keep)
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit("abc"), .keep)
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit("nan"), .keep)
        XCTAssertEqual(ModelSettingsApply.loopOmegaEdit("1e"), .keep)

        XCTAssertNil(ModelSettingsApply.loopOmegaRejection(""))
        XCTAssertNil(ModelSettingsApply.loopOmegaRejection("0.15"))
        XCTAssertNotNil(ModelSettingsApply.loopOmegaRejection("-1"))
        XCTAssertNotNil(ModelSettingsApply.loopOmegaRejection("abc"))
    }

    // MARK: the ref picker

    func testRefPickerOffersTheServersTwoRefs() {
        XCTAssertEqual(ModelSettingsApply.LoopRefChoice.allCases.map(\.rawValue), ["first", "prev"])
        XCTAssertEqual(ModelSettingsApply.LoopRefChoice.first.label, "First pass")
        XCTAssertEqual(ModelSettingsApply.LoopRefChoice.prev.label, "Previous pass")
        XCTAssertNil(ModelSettingsApply.LoopRefChoice(rawValue: "later"))
    }

    // MARK: the loopcd object's shape

    func testLoopCdObjectWritesOnlyTheKeysTheFieldsSet() throws {
        XCTAssertNil(ModelSettingsApply.loopCdObject(omega: nil, ref: nil),
                     "nothing set writes nothing; a stored shape stays as written")
        let omegaOnly = try XCTUnwrap(ModelSettingsApply.loopCdObject(omega: 0.15, ref: nil))
        XCTAssertEqual(omegaOnly.count, 1)
        XCTAssertEqual(omegaOnly["omega"] as? Double, 0.15)
        let both = try XCTUnwrap(ModelSettingsApply.loopCdObject(omega: 0, ref: "prev"))
        XCTAssertEqual(both["omega"] as? Double, 0, "0 is a value: off, not unset")
        XCTAssertEqual(both["ref"] as? String, "prev")
        XCTAssertEqual(both.count, 2)
    }

    func testStoredLoopCdReadsBackIntoTheFields() {
        let fields = ModelSettingsApply.loopCdFields(["omega": 0.15, "ref": "first"])
        XCTAssertEqual(fields.omegaText, "0.15")
        XCTAssertEqual(fields.ref, "first")
        let mode = ModelSettingsApply.loopCdFields("hidden")
        XCTAssertEqual(mode.omegaText, "")
        XCTAssertEqual(mode.ref, "", "a mode name is not a ω/ref pair")
        let none = ModelSettingsApply.loopCdFields(nil)
        XCTAssertEqual(none.omegaText, "")
        XCTAssertEqual(none.ref, "")
        let unknown = ModelSettingsApply.loopCdFields(["ref": "later"])
        XCTAssertEqual(unknown.ref, "", "a ref the picker does not offer reads as unset")
        let garbage = ModelSettingsApply.loopCdFields(["omega": "0.15"])
        XCTAssertEqual(garbage.omegaText, "", "hand-edited garbage reads as blank")
    }

    // MARK: the sidecar probe

    func testSidecarProbeReadsTheDefaultLocationOnly() throws {
        let d = try dir("probe")
        XCTAssertFalse(ModelSettingsApply.loopSidecarPresent(modelDir: d))
        try FileManager.default.createDirectory(atPath: d + "/loop", withIntermediateDirectories: true)
        XCTAssertFalse(ModelSettingsApply.loopSidecarPresent(modelDir: d), "an empty loop/ folder is not a sidecar")
        try Data([123]).write(to: URL(fileURLWithPath: d + "/loop/loop_adapter_mlx.json"))
        XCTAssertTrue(ModelSettingsApply.loopSidecarPresent(modelDir: d))
    }
}
