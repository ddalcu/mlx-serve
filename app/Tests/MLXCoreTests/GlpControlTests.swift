import XCTest
@testable import MLXCore

/// The GLP control's pure logic: the per-conversation choice, the request field
/// it produces, the label the composer shows, the server's vector rows, and the
/// refusal message a 400 carries.
final class GlpControlTests: XCTestCase {

    private let launch = GlpDefault(name: "Launch", layers: 4, firstLayer: 2, lastLayer: 5,
                                    alpha: 1.0, hook: "resid")
    private let vector = GlpVector(id: "0123456789abcdef", name: "Sarcasm", layers: 3,
                                   firstLayer: 1, lastLayer: 3, width: 4096,
                                   alphaDefault: 0.7, baseModel: "qwen4", hook: "resid",
                                   launch: false)

    // MARK: - State → request field

    func testAutoSendsNoField() throws {
        XCTAssertNil(GlpChoice.auto.requestField)
        let body = try body(glp: .auto)
        XCTAssertNil(body["glp"], "auto must leave the field out so the server's launch default wins")
    }

    func testOffSendsFalse() throws {
        XCTAssertEqual(GlpChoice.off.requestField, .off)
        let body = try body(glp: .off)
        XCTAssertEqual(body["glp"] as? Bool, false)
    }

    func testVectorSendsIdAndAlpha() throws {
        let choice = GlpChoice.vector(id: "0123456789abcdef", alpha: 0.5)
        XCTAssertEqual(choice.requestField, .vector(id: "0123456789abcdef", alpha: 0.5))
        let body = try body(glp: choice)
        let glp = try XCTUnwrap(body["glp"] as? [String: Any])
        XCTAssertEqual(glp["id"] as? String, "0123456789abcdef")
        XCTAssertEqual(glp["alpha"] as? Double, 0.5)
    }

    // MARK: - Effective label

    func testAutoWithLaunchIsSteeredAndMarkedAuto() {
        let effective = GlpChoice.auto.effective(launch: launch, vectors: [vector])
        XCTAssertTrue(effective.isSteered)
        XCTAssertTrue(effective.isAuto)
        XCTAssertEqual(effective.label, "GLP · Launch · α 1.0")
    }

    func testAutoWithoutLaunchIsOff() {
        let effective = GlpChoice.auto.effective(launch: nil, vectors: [vector])
        XCTAssertFalse(effective.isSteered)
        XCTAssertFalse(effective.isAuto)
        XCTAssertEqual(effective.label, "GLP off")
    }

    func testOffIsOffEvenWithALaunchVector() {
        let effective = GlpChoice.off.effective(launch: launch, vectors: [vector])
        XCTAssertFalse(effective.isSteered)
        XCTAssertEqual(effective.label, "GLP off")
    }

    func testVectorUsesItsNameAndAlpha() {
        let effective = GlpChoice.vector(id: vector.id, alpha: 0.75)
            .effective(launch: launch, vectors: [vector])
        XCTAssertTrue(effective.isSteered)
        XCTAssertFalse(effective.isAuto)
        XCTAssertEqual(effective.label, "GLP · Sarcasm · α 0.75")
    }

    func testVectorMissingFromTheListIsSaidToBeUnloaded() {
        // Until the list is read the name is not known yet: the id stands in, and nothing is called unloaded.
        let waiting = GlpChoice.vector(id: "deadbeefdeadbeef", alpha: 1)
            .effective(launch: nil, vectors: [], listed: false)
        XCTAssertEqual(waiting.label, "GLP · deadbeefdeadbeef · α 1.0")
        XCTAssertFalse(waiting.isMissing)
        let effective = GlpChoice.vector(id: "deadbeefdeadbeef", alpha: 1)
            .effective(launch: nil, vectors: [])
        XCTAssertEqual(effective.label, "GLP · an unloaded vector · α 1.0")
        XCTAssertTrue(effective.isMissing)
    }

    func testAlphaFormattingKeepsOneDecimalAndTrimsTheRest() {
        XCTAssertEqual(GlpChoice.formatAlpha(1), "1.0")
        XCTAssertEqual(GlpChoice.formatAlpha(0.5), "0.5")
        XCTAssertEqual(GlpChoice.formatAlpha(0.75), "0.75")
        XCTAssertEqual(GlpChoice.formatAlpha(0), "0.0")
    }

    // MARK: - Server rows

    func testDecodesTheVectorList() throws {
        let json = """
        {"data":[{"id":"0123456789abcdef","name":"Sarcasm","layers":3,"first_layer":1,
        "last_layer":3,"width":4096,"alpha_default":0.7,"base_model":"qwen4",
        "hook":"resid","launch":false}]}
        """
        let rows = try GlpVector.decodeList(Data(json.utf8))
        XCTAssertEqual(rows, [vector])
        XCTAssertEqual(rows.first?.layersLabel, "layers 1..3")
    }

    func testDecodesThePropsLaunchDefault() {
        let props: [String: Any] = ["glp": ["name": "Launch", "layers": 4, "first_layer": 2,
                                           "last_layer": 5, "alpha": 0.8, "hook": "resid"]]
        XCTAssertEqual(GlpDefault.parse(props), GlpDefault(name: "Launch", layers: 4, firstLayer: 2,
                                                           lastLayer: 5, alpha: 0.8, hook: "resid"))
        XCTAssertNil(GlpDefault.parse([:]), "a model launched without --glp has no default")
    }

    // MARK: - Persistence

    func testChoiceSurvivesAChatSessionRoundTrip() throws {
        var session = ChatSession(title: "Steered")
        session.glp = .vector(id: vector.id, alpha: 0.7)
        let back = try JSONDecoder().decode(ChatSession.self, from: JSONEncoder().encode(session))
        XCTAssertEqual(back.glp, session.glp)
    }

    func testSessionSavedBeforeGlpDecodesAsAuto() throws {
        var session = ChatSession(title: "Old")
        session.glp = .off
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(session)) as? [String: Any])
        object.removeValue(forKey: "glp")
        let back = try JSONDecoder().decode(ChatSession.self,
                                            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertEqual(back.glp, .auto)
    }

    // MARK: - Refusal

    func testAGlpRefusalShowsTheServersMessage() {
        let message = "vector 0123456789abcdef was built for qwen4, this model is gemma4"
        let notice = ChatErrorNotice.from(APIError.badStatus(code: 400, detail: message))
        XCTAssertEqual(notice.kind, .generic)
        XCTAssertTrue(notice.message.contains(message), "the server's reason must reach the card verbatim")
    }

    // MARK: - Helpers

    private func body(glp: GlpChoice) throws -> [String: Any] {
        let data = try APIClient.chatRequestBody(messages: [], maxTokens: 64, temperature: 0.8,
                                                 enableThinking: false, glp: glp)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }
}
