import XCTest
@testable import MLXCore

/// GLP in Model Settings: JSON round-trip, default order, list edits and reload detection.
final class GlpControlTests: XCTestCase {

    func testDisabledVectorRoundTripsAndDefaultsTrue() {
        let on = ModelOverride(json: ["glp": [["path": "/tmp/on.gguf"]]])
        XCTAssertNil(on.glpVectors.first?.json["enabled"])   // true stays implicit

        let off = ModelOverride(json: ["glp": [["path": "/tmp/off.gguf", "enabled": false]]])
        XCTAssertEqual(off.glpVectors.first?.enabled, false)
        XCTAssertEqual(off.glpVectors.first?.json["enabled"] as? Bool, false)

        let round = ModelOverride(json: ["glp": off.glpVectors.map(\.json)])
        XCTAssertEqual(round.glpVectors.first?.enabled, false)
    }

    func testModelOverrideRoundTripsItsGlpList() {
        let original = ModelOverride(json: [
            "glp": [
                ["path": "/tmp/a.gguf", "alpha": 1.5],
                ["path": "/tmp/b.gguf"],
            ],
            "unknown_future_key": ["keep": true],
        ])
        XCTAssertEqual(original.glpVectors.map(\.path), ["/tmp/a.gguf", "/tmp/b.gguf"])
        XCTAssertEqual(original.glpVectors[0].alpha, 1.5)
        XCTAssertNil(original.glpVectors[1].alpha)
        XCTAssertTrue(original.hasSettings)
        let json = original.json
        let vectors = try! XCTUnwrap(json["glp"] as? [[String: Any]])
        XCTAssertEqual(vectors.count, 2)
        XCTAssertEqual(vectors[0]["alpha"] as? Double, 1.5)
        XCTAssertNil(vectors[1]["alpha"])
        XCTAssertNotNil(json["unknown_future_key"])
        let reread = ModelOverride(json: json)
        XCTAssertEqual(reread, original)
        let malformed = ModelOverride(json: ["glp": [["alpha": 1.0]]])
        XCTAssertNotNil(malformed.json["glp"], "an entry the app cannot read must not be silently dropped")
    }

    func testListEditsMakeTheFirstEntryTheDefault() {
        let a = GlpVectorSpec(path: "/tmp/a.gguf", alpha: 1.0)
        let b = GlpVectorSpec(path: "/tmp/b.gguf", alpha: 0.5)
        XCTAssertEqual(GlpVectorList.adding(path: "/tmp/c.gguf", alpha: 0.5, to: [a, b]).map(\.path), [a.path, b.path, "/tmp/c.gguf"])
        XCTAssertEqual(GlpVectorList.adding(path: "/tmp/c.gguf", alpha: 0.5, to: [a, b]).last?.alpha, 0.5)
        XCTAssertEqual(GlpVectorList.removing(path: a.path, from: [a, b]).map(\.path), [b.path])
        XCTAssertEqual(GlpVectorList.makingDefault(path: b.path, in: [a, b]).map(\.path), [b.path, a.path])
    }

    func testChangingGlpNeedsAReloadButAliasesDoNotChangeThat() {
        var a = ModelOverride()
        a.glpVectors = [GlpVectorSpec(path: "/tmp/a.gguf", alpha: 1.0)]
        var b = a
        XCTAssertFalse(a.changesLoad(from: b))
        b.glpVectors[0].alpha = 0.5
        XCTAssertTrue(a.changesLoad(from: b))
        b = a
        b.alias = "another-name"
        XCTAssertFalse(a.changesLoad(from: b))
    }

    func testOnlyQwen4PacksOfferTheGlpSection() {
        XCTAssertTrue(ModelSettingsApply.hasGlpRoute(modelType: "qwen4_exp"))
        XCTAssertTrue(ModelSettingsApply.hasGlpRoute(modelType: "qwen4_moe_text"))
        XCTAssertFalse(ModelSettingsApply.hasGlpRoute(modelType: "qwen3_5"))
        XCTAssertFalse(ModelSettingsApply.hasGlpRoute(modelType: nil))
    }
}
