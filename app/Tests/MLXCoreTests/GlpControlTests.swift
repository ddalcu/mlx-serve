import XCTest
@testable import MLXCore

/// GLP in Model Settings: the `{path, alpha?}` round trip, what it leaves alone, and reload detection.
final class GlpControlTests: XCTestCase {

    func testTheGlpVectorRoundTripsAndAnUnreadableValueIsKept() {
        let original = ModelOverride(json: ["glp": ["path": "/v/a.gguf", "alpha": 1.5], "unknown_future_key": true])
        XCTAssertEqual(original.glpPath, "/v/a.gguf")
        XCTAssertEqual(original.glpAlpha, 1.5)
        XCTAssertTrue(original.hasSettings)
        XCTAssertEqual(ModelOverride(json: original.json), original)

        let fileAlpha = ModelOverride(json: ["glp": ["path": "/v/a.gguf"]])
        XCTAssertNil(fileAlpha.glpAlpha)
        XCTAssertTrue(fileAlpha.glpEnabled)
        XCTAssertNil((fileAlpha.json["glp"] as? [String: Any])?["alpha"])
        XCTAssertNil((fileAlpha.json["glp"] as? [String: Any])?["enabled"])

        let disabled = ModelOverride(json: ["glp": ["path": "/v/a.gguf", "alpha": 1.25, "enabled": false]])
        XCTAssertEqual(disabled.glpPath, "/v/a.gguf")
        XCTAssertEqual(disabled.glpAlpha, 1.25)
        XCTAssertFalse(disabled.glpEnabled)
        XCTAssertEqual((disabled.json["glp"] as? [String: Any])?["enabled"] as? Bool, false)
        XCTAssertEqual(ModelOverride(json: disabled.json), disabled)

        let list = ModelOverride(json: ["glp": [["path": "/v/a.gguf"]]])
        XCTAssertNil(list.glpPath)
        XCTAssertNotNil(list.json["glp"], "a value the app cannot read must not be silently dropped")
    }

    func testChangingGlpNeedsAReloadButAnAliasDoesNot() {
        var a = ModelOverride()
        a.glpPath = "/v/a.gguf"
        var b = a
        b.glpAlpha = 0.5
        XCTAssertTrue(a.changesLoad(from: b))
        b = a
        b.glpEnabled = false
        XCTAssertTrue(a.changesLoad(from: b))
        b = a
        b.alias = "another-name"
        XCTAssertFalse(a.changesLoad(from: b))
    }

    func testOnlyGlpCapablePacksOfferTheGlpSection() {
        XCTAssertTrue(ModelSettingsApply.hasGlpRoute(modelType: "qwen4_exp"))
        XCTAssertTrue(ModelSettingsApply.hasGlpRoute(modelType: "qwen4_moe_text"))
        XCTAssertTrue(ModelSettingsApply.hasGlpRoute(modelType: "deepseek_v41"))
        XCTAssertFalse(ModelSettingsApply.hasGlpRoute(modelType: "qwen3_5"))
        XCTAssertFalse(ModelSettingsApply.hasGlpRoute(modelType: nil))
        XCTAssertEqual(ModelSettingsApply.glpBrowseURL.absoluteString,
                       "https://huggingface.co/models?library=gguf&sort=created&search=glp")
    }

    func testChangingAnUnloadedVectorRefreshesThePickerWithoutLoadingWeights() {
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: true, loaded: false, isStartupModel: false,
                                               glpChanged: true), .refresh)
        XCTAssertEqual(ModelSettingsApply.plan(serverRunning: false, loaded: false, isStartupModel: false,
                                               glpChanged: true), .saveOnly)
    }
}
