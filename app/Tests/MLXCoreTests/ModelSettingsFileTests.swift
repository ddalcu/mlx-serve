import XCTest
@testable import MLXCore

/// `~/.mlx-serve/model-settings.json` is the SERVER's file (`src/host/registry/model_settings.zig`);
/// the app only edits it, so it must write exactly the server's keys and never
/// drop a key it does not know.
final class ModelSettingsFileTests: XCTestCase {

    private func tempPath() -> String {
        NSTemporaryDirectory() + "model-settings-\(UUID().uuidString)/model-settings.json"
    }

    func testRoundTripKeepsOnlySetFieldsAndTrimsTheSlash() throws {
        let path = tempPath()
        var file = ModelSettingsFile.load(path: path)
        XCTAssertTrue(file.isEmpty)
        file.set(ModelOverride(ctxSize: 65_536, kvQuant: .bits8, mtp: false), for: "/m/a/")
        try file.save(path: path)

        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"ctx_size\" : 65536"), text)
        XCTAssertTrue(text.contains("\"kv_quant\" : \"8\""), text)
        XCTAssertTrue(text.contains("\"mtp\" : false"), text)
        XCTAssertTrue(text.contains("\"/m/a\""), "trailing slash must be trimmed: \(text)")

        let back = ModelSettingsFile.load(path: path)
        XCTAssertEqual(back.override(for: "/m/a"), ModelOverride(ctxSize: 65_536, kvQuant: .bits8, mtp: false))
        XCTAssertEqual(back.override(for: "/m/a/"), back.override(for: "/m/a"))
        XCTAssertNil(back.override(for: "/m/b"))
    }

    func testMtpAcceptanceRoundTripsByName() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        file.set(ModelOverride(mtp: true, mtpAcceptance: .typical), for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"mtp_acceptance\" : \"typical\""), text)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/a")?.mtpAcceptance, .typical)
        XCTAssertEqual(ModelOverride(json: ["mtp_acceptance": "fast"]).mtpAcceptance, nil)
    }

    func testMtpGreedyTailRoundTripsAsABoolean() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        file.set(ModelOverride(mtpGreedyTail: true), for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"mtp_greedy_tail\" : true"), text)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/a")?.mtpGreedyTail, true)
        XCTAssertNil(ModelOverride(json: ["mtp_greedy_tail": "yes"]).mtpGreedyTail)
    }

    func testInt8PrefillRoundTripsAsABoolean() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        file.set(ModelOverride(int8Prefill: true), for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"int8_prefill\" : true"), text)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/a")?.int8Prefill, true)
        XCTAssertNil(ModelOverride(json: ["int8_prefill": "yes"]).int8Prefill)
    }

    func testLoopCdRoundTripsAModeAndAnythingElseIsCustomUntilOffClearsIt() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        file.set(ModelOverride(json: ["loopcd": "adaptive"]), for: "/m/a")
        file.set(ModelOverride(json: ["loopcd": ["mode": "logits", "omega": 0.4]]), for: "/m/b")
        file.set(ModelOverride(json: ["loopcd": "bogus"]), for: "/m/c")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"loopcd\" : \"adaptive\""), text)
        var back = ModelSettingsFile.load(path: path)
        XCTAssertEqual(back.override(for: "/m/a")?.loopCdSelection, "adaptive")
        XCTAssertEqual(back.override(for: "/m/b")?.loopCdSelection, "custom")
        XCTAssertEqual(back.override(for: "/m/c")?.loopCdSelection, "custom")
        XCTAssertEqual(ModelOverride(json: ["loopcd": "off"]).loopCdSelection, "")
        XCTAssertTrue(ModelOverride(json: ["loopcd": "hidden"]).changesLoad(from: ModelOverride()))

        var b = try XCTUnwrap(back.override(for: "/m/b"))
        b.loopCdSelection = "custom"
        XCTAssertEqual(b, back.override(for: "/m/b"))
        b.loopCdSelection = ""
        XCTAssertTrue(b.changesLoad(from: try XCTUnwrap(back.override(for: "/m/b"))))
        back.set(b, for: "/m/b")
        XCTAssertNil(back.override(for: "/m/b"))
    }

    func testAneRoundTripsAsABoolean() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        var o = ModelOverride()
        o.ane = true
        file.set(o, for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"ane\" : true"), text)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/a")?.ane, true)
        XCTAssertNil(ModelOverride(json: ["ane": "yes"]).ane)
        XCTAssertTrue(o.changesLoad(from: ModelOverride()), "the engine is chosen at load")
    }

    func testTheEnginePickerWritesEngineAndRetiresTheAneSwitch() throws {
        var o = ModelOverride(json: ["ane": true])
        XCTAssertEqual(o.engineChoice, "ane", "an older file's switch reads as the engine")
        XCTAssertEqual(ModelOverride(json: ["ane": false]).engineChoice, "mlx")
        o.engineChoice = "mlx"
        XCTAssertEqual(o.json["engine"] as? String, "mlx")
        XCTAssertNil(o.json["ane"], "one key decides")
        o.engineChoice = nil
        XCTAssertTrue(o.isEmpty)
        XCTAssertEqual(ModelOverride(json: ["engine": "llama"]).engineChoice, "llama")
        XCTAssertTrue(ModelOverride(json: ["engine": "ds4"]).changesLoad(from: ModelOverride()))
    }

    /// `chat_template_kwargs` round-trips as one object: the rows the sheet
    /// edits are exactly what the server reads, typed values kept.
    func testChatTemplateKwargsRoundTripAsOneObject() throws {
        let path = tempPath()
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        try """
        {"/m/a": {"chat_template_kwargs": {"preserve_thinking": true, "other": 1}}}
        """.write(toFile: path, atomically: true, encoding: .utf8)
        var file = ModelSettingsFile.load(path: path)
        var o = file.override(for: "/m/a")!
        XCTAssertEqual(o.templateKwargs["preserve_thinking"] as? Bool, true)
        XCTAssertTrue(o.hasSettings)

        o.templateKwargs["preserve_thinking"] = false
        o.templateKwargs["other"] = nil
        file.set(o, for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"preserve_thinking\" : false"), text)
        XCTAssertFalse(text.contains("other"), text)

        o.templateKwargs = [:]
        file.set(o, for: "/m/a")
        try file.save(path: path)
        XCTAssertTrue(ModelSettingsFile.load(path: path).isEmpty)
    }

    func testAnEmptyOverrideRemovesTheEntry() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        file.set(ModelOverride(ctxSize: 4096), for: "/m/a")
        file.set(ModelOverride(), for: "/m/a")
        try file.save(path: path)
        XCTAssertTrue(ModelSettingsFile.load(path: path).isEmpty)
    }

    /// A future server field must survive an app-side edit of another model.
    func testUnknownKeysSurviveASave() throws {
        let path = tempPath()
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        try """
        {"/m/a": {"ctx_size": 8192, "prefix_cache_mem": 123}, "/m/b": {"mtp": true}}
        """.write(toFile: path, atomically: true, encoding: .utf8)
        var file = ModelSettingsFile.load(path: path)
        XCTAssertEqual(file.override(for: "/m/a")?.ctxSize, 8192)
        XCTAssertEqual(file.override(for: "/m/b")?.mtp, true)
        file.set(ModelOverride(ctxSize: 8192, kvQuant: .off), for: "/m/a")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"prefix_cache_mem\" : 123"), text)
        XCTAssertTrue(text.contains("\"kv_quant\" : \"off\""), text)
        XCTAssertEqual(ModelSettingsFile.load(path: path).override(for: "/m/b")?.mtp, true)
    }

    func testAMalformedFileLoadsEmptyAndABadValueIsIgnored() throws {
        let path = tempPath()
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        try "{nope".write(toFile: path, atomically: true, encoding: .utf8)
        XCTAssertTrue(ModelSettingsFile.load(path: path).isEmpty)
        try #"{"/m/a": {"kv_quant": "16", "ctx_size": "big"}}"#.write(toFile: path, atomically: true, encoding: .utf8)
        XCTAssertNil(ModelSettingsFile.load(path: path).override(for: "/m/a"))
    }

    /// `alias` is the server's request name for the model: it round-trips,
    /// an alias alone keeps the entry, and a taken or malformed name is refused.
    func testAliasRoundTripsAndIsValidated() throws {
        let path = tempPath()
        var file = ModelSettingsFile()
        var o = ModelOverride()
        o.alias = "qwen"
        XCTAssertTrue(o.hasSettings)
        file.set(o, for: "/m/a/")
        try file.save(path: path)
        let text = try String(contentsOfFile: path, encoding: .utf8)
        XCTAssertTrue(text.contains("\"alias\" : \"qwen\""), text)
        let back = ModelSettingsFile.load(path: path)
        XCTAssertEqual(back.override(for: "/m/a")?.alias, "qwen")
        XCTAssertEqual(back.pathUsingAlias("qwen", except: "/m/b"), "/m/a")
        XCTAssertNil(back.pathUsingAlias("qwen", except: "/m/a/"))

        for bad in ["", "mlx-serve", "x@peer", "org/x", "two words", "a\"b"] {
            XCTAssertFalse(ModelOverride.isValidAlias(bad), bad)
        }
        XCTAssertTrue(ModelOverride.isValidAlias("qwen3.6-27b:4bit"))
    }

    /// The server reads the alias per request, so an alias-only edit never
    /// reloads the model.
    func testAnAliasOnlyEditNeedsNoReload() {
        var before = ModelOverride(ctxSize: 8192)
        var after = before
        after.alias = "q"
        XCTAssertFalse(after.changesLoad(from: before))
        after.ctxSize = 4096
        XCTAssertTrue(after.changesLoad(from: before))
        before.extra["future"] = 1
        XCTAssertTrue(ModelOverride(ctxSize: 8192).changesLoad(from: before))
    }

    /// The overflow card's button goes to the per-model sheet only when that
    /// model already has overrides; otherwise Settings, as before.
    func testContextIncreaseTarget() {
        XCTAssertEqual(ContextIncreaseTarget.resolve(hasOverride: true), .modelSettings)
        XCTAssertEqual(ContextIncreaseTarget.resolve(hasOverride: false), .appSettings)
    }

    func testHiddenOnlyLoopCdRouteSupportsDefaultOffHiddenAndCustom() {
        var o = ModelOverride()
        XCTAssertEqual(o.loopCdSelection(for: .hiddenOnly), "")
        o.setLoopCdSelection("off")
        XCTAssertEqual(o.loopCd as? String, "off")
        XCTAssertEqual(o.loopCdSelection(for: .hiddenOnly), "off")
        o.setLoopCdSelection("hidden")
        XCTAssertEqual(o.loopCd as? String, "hidden")
        XCTAssertEqual(o.loopCdSelection(for: .hiddenOnly), "hidden")
        o.loopCd = "logits"
        XCTAssertEqual(o.loopCdSelection(for: .hiddenOnly), "custom", "unsupported mode on hiddenOnly stays custom")
        o.setLoopCdSelection("")
        XCTAssertNil(o.loopCd)
        XCTAssertEqual(ModelSettingsApply.loopCdRoute(modelType: "inkling2_loop"), .inkling2)
        XCTAssertEqual(ModelSettingsApply.loopCdRoute(modelType: "looped_qwen38"), .hiddenOnly)
        XCTAssertNil(ModelSettingsApply.loopCdRoute(modelType: "qwen3_5"))
    }
}

/// The gauge and the turn budget read the context the SERVER advertises for
/// the live model; it already reflects `--ctx-size` and, now, the per-model
/// override. The slider is only the answer while no server has reported one.
final class EffectiveContextLengthTests: XCTestCase {
    @MainActor func testTheLiveModelOutranksTheGlobalSlider() {
        XCTAssertEqual(AgentEngine.effectiveContextLength(appContextSize: 16_384, modelContextLength: 65_536), 65_536)
        XCTAssertEqual(AgentEngine.effectiveContextLength(appContextSize: 16_384, modelContextLength: nil), 16_384)
        XCTAssertEqual(AgentEngine.effectiveContextLength(appContextSize: 0, modelContextLength: 0), 32_768)
    }
}
