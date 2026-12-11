import XCTest
@testable import MLXCore

/// The GLP control's pure logic: the per-conversation choice, the request field
/// it produces, the chip's state, the model's vector list and the body that
/// saves it, the refusal message a 400 carries, and the reload line.
final class GlpControlTests: XCTestCase {

    private let modelDefault = GlpDefault(id: "aa6c7b8c1bf0dc79", name: "glp-qwen4",
                                          layers: 39, firstLayer: 1, lastLayer: 39,
                                          alpha: 1.0, hook: "residual_stream_post_layer")
    private let defaultEntry = GlpVector(id: "aa6c7b8c1bf0dc79", path: "/tmp/default.gguf",
                                         name: "glp-qwen4", layers: 39, firstLayer: 1,
                                         lastLayer: 39, width: 8192, alpha: 1.0, isDefault: true)
    private let vector = GlpVector(id: "0123456789abcdef", path: "/tmp/sarcasm.gguf",
                                   name: "Sarcasm", layers: 3, firstLayer: 1, lastLayer: 3,
                                   width: 4096, alpha: 0.7, isDefault: false)

    // MARK: - State → request field

    func testAutoSendsNoField() throws {
        XCTAssertNil(GlpChoice.auto.requestField)
        let body = try body(glp: .auto)
        XCTAssertNil(body["glp"], "auto must leave the field out so the model's default wins")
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

    // MARK: - Chip state

    func testAutoWithADefaultIsSteeredAndMarkedAuto() {
        let effective = GlpChoice.auto.effective(modelDefault: modelDefault,
                                                 vectors: [defaultEntry, vector])
        XCTAssertTrue(effective.isSteered)
        XCTAssertTrue(effective.isAuto)
        XCTAssertFalse(effective.isProblem)
        XCTAssertEqual(effective.label, "GLP α 1.0")
        XCTAssertEqual(effective.name, "glp-qwen4")
    }

    func testAutoWithoutADefaultIsOff() {
        let effective = GlpChoice.auto.effective(modelDefault: nil, vectors: [vector])
        XCTAssertFalse(effective.isSteered)
        XCTAssertFalse(effective.isAuto)
        XCTAssertEqual(effective.label, "GLP off")
    }

    func testOffIsOffEvenWithADefault() {
        let effective = GlpChoice.off.effective(modelDefault: modelDefault, vectors: [defaultEntry])
        XCTAssertFalse(effective.isSteered)
        XCTAssertEqual(effective.label, "GLP off")
    }

    func testVectorUsesItsNameAndAlpha() {
        let effective = GlpChoice.vector(id: vector.id!, alpha: 0.75)
            .effective(modelDefault: modelDefault, vectors: [defaultEntry, vector])
        XCTAssertTrue(effective.isSteered)
        XCTAssertFalse(effective.isAuto)
        XCTAssertEqual(effective.label, "GLP α 0.75")
        XCTAssertEqual(effective.name, "Sarcasm")
    }

    func testVectorMissingFromTheListIsUnavailableAndItsIdIsNeverShown() {
        // Before the list answers the choice is unconfirmed; after an empty list it is unavailable. Neither shows the id.
        let waiting = GlpChoice.vector(id: "deadbeefdeadbeef", alpha: 1)
            .effective(modelDefault: nil, vectors: [], listed: false)
        XCTAssertTrue(waiting.isChecking)
        XCTAssertFalse(waiting.isSteered)
        XCTAssertNil(waiting.name)
        XCTAssertEqual(waiting.label, "GLP …")
        let effective = GlpChoice.vector(id: "deadbeefdeadbeef", alpha: 1)
            .effective(modelDefault: nil, vectors: [])
        XCTAssertTrue(effective.isMissing)
        XCTAssertTrue(effective.isProblem)
        XCTAssertFalse(effective.isSteered)
        XCTAssertNil(effective.name)
        XCTAssertEqual(effective.label, "GLP unavailable")
    }

    func testTurnOnWithNoUsableVectorOffersThePickerInsteadOfAFakeOnState() {
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .auto, modelDefault: nil, vectors: [], listed: true), .addVector)
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .off, modelDefault: nil, vectors: [], listed: true), .addVector)
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .vector(id: "deadbeefdeadbeef", alpha: 1),
                                          modelDefault: nil, vectors: [], listed: true), .addVector)
        // While the list is unconfirmed, turning on must not open a picker or change the choice.
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .auto, modelDefault: nil, vectors: [], listed: false), .checking)
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .off, modelDefault: modelDefault, vectors: [], listed: true), .available)
        XCTAssertEqual(GlpTurnOnPlan.plan(choice: .off, modelDefault: nil, vectors: [vector], listed: true), .available)
    }

    func testAListedEntryWithAProblemMakesTheChipAProblem() {
        let broken = GlpVector(id: nil, path: "/tmp/broken.gguf", name: "Broken", layers: 0,
                               firstLayer: 0, lastLayer: 0, width: 0, alpha: 1.0,
                               isDefault: false, problem: "not a GLP vector")
        let effective = GlpChoice.auto.effective(modelDefault: modelDefault,
                                                 vectors: [defaultEntry, broken])
        XCTAssertTrue(effective.isSteered)
        XCTAssertTrue(effective.hasProblem)
        XCTAssertTrue(effective.isProblem)
        XCTAssertEqual(broken.problemLabel, "not a GLP vector")
    }

    func testABrokenEntryWithoutAReasonReadsAsUnloaded() {
        let broken = GlpVector(id: nil, path: "/tmp/broken.gguf", name: "Broken", layers: 0,
                               firstLayer: 0, lastLayer: 0, width: 0, alpha: 1.0,
                               isDefault: false)
        XCTAssertEqual(broken.problemLabel, "unloaded")
    }

    func testAlphaFormattingKeepsOneDecimalAndTrimsTheRest() {
        XCTAssertEqual(GlpChoice.formatAlpha(1), "1.0")
        XCTAssertEqual(GlpChoice.formatAlpha(0.5), "0.5")
        XCTAssertEqual(GlpChoice.formatAlpha(0.75), "0.75")
        XCTAssertEqual(GlpChoice.formatAlpha(0), "0.0")
    }

    // MARK: - Parsing

    func testDecodesThePropsGlp() throws {
        let json = """
        {"glp":{"default":{"id":"aa6c7b8c1bf0dc79","name":"glp-qwen4","layers":39,
        "first_layer":1,"last_layer":39,"alpha":1.0,"hook":"residual_stream_post_layer"},
        "vectors":[{"id":"aa6c7b8c1bf0dc79","path":"/tmp/default.gguf","name":"glp-qwen4",
        "layers":39,"first_layer":1,"last_layer":39,"width":8192,"alpha":1.0,
        "default":true,"problem":null}]}}
        """
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let props = try XCTUnwrap(GlpProps.parse(object))
        XCTAssertEqual(props.defaultVector, modelDefault)
        XCTAssertEqual(props.vectors, [defaultEntry])
        XCTAssertEqual(props.vectors.first?.layersLabel, "layers 1..39")
    }

    func testPropsWithoutGlpHasNoState() {
        XCTAssertNil(GlpProps.parse([:]))
        XCTAssertNil(GlpProps.parse(["glp": ["default": NSNull(), "vectors": []]])?.defaultVector)
    }

    func testDecodesTheModelState() throws {
        let json = """
        {"model":"qwen4","key":"qwen4","takes_vectors":true,"loaded":true,
        "default":{"id":"aa6c7b8c1bf0dc79","name":"glp-qwen4","layers":39,"first_layer":1,
        "last_layer":39,"alpha":1.0,"hook":"residual_stream_post_layer"},
        "vectors":[{"id":"aa6c7b8c1bf0dc79","path":"/tmp/default.gguf","name":"glp-qwen4",
        "layers":39,"first_layer":1,"last_layer":39,"width":8192,"alpha":1.0,
        "default":true,"problem":null},
        {"id":null,"path":"/tmp/broken.gguf","name":"Broken","layers":0,"first_layer":0,
        "last_layer":0,"width":0,"alpha":1.0,"default":false,"problem":"not a GLP vector"}]}
        """
        let state = try GlpModelState.decode(Data(json.utf8))
        XCTAssertEqual(state.model, "qwen4")
        XCTAssertTrue(state.takesVectors)
        XCTAssertTrue(state.loaded)
        XCTAssertFalse(state.loading)
        XCTAssertEqual(state.reload, .none)
        XCTAssertEqual(state.defaultVector, modelDefault)
        XCTAssertEqual(state.vectors.count, 2)
        XCTAssertEqual(state.vectors[1].problem, "not a GLP vector")
        XCTAssertNil(state.vectors[1].id)
    }

    // MARK: - List edits → POST body

    func testAddToAnEmptyListGoesFirst() throws {
        let requests = GlpVectorList.adding(path: "/tmp/new.gguf", to: [])
        XCTAssertEqual(requests, [GlpVectorRequest(path: "/tmp/new.gguf", alpha: nil)])
        XCTAssertEqual(try paths(requests), ["/tmp/new.gguf"])
    }

    func testAddAppendsWhenTheModelHasVectors() throws {
        let requests = GlpVectorList.adding(path: "/tmp/new.gguf", to: [defaultEntry, vector])
        XCTAssertEqual(try paths(requests), ["/tmp/default.gguf", "/tmp/sarcasm.gguf", "/tmp/new.gguf"])
        XCTAssertEqual(requests.last?.alpha, nil, "a new vector keeps the file's own strength")
    }

    func testRemoveDropsTheEntry() throws {
        let requests = GlpVectorList.removing(path: "/tmp/sarcasm.gguf", from: [defaultEntry, vector])
        XCTAssertEqual(try paths(requests), ["/tmp/default.gguf"])
    }

    func testMakeDefaultMovesTheEntryToTheFront() throws {
        let requests = GlpVectorList.makingDefault(path: "/tmp/sarcasm.gguf",
                                                   in: [defaultEntry, vector])
        XCTAssertEqual(try paths(requests), ["/tmp/sarcasm.gguf", "/tmp/default.gguf"])
        XCTAssertEqual(requests.first?.alpha, 0.7, "the entry keeps its strength")
    }

    func testSaveBodyNamesTheModelAndCarriesAlpha() throws {
        let requests = [GlpVectorRequest(path: "/tmp/a.gguf", alpha: 0.5),
                        GlpVectorRequest(path: "/tmp/b.gguf", alpha: nil)]
        let body = GlpVectorList.body(model: "qwen4", vectors: requests)
        XCTAssertEqual(body["model"] as? String, "qwen4")
        let vectors = try XCTUnwrap(body["vectors"] as? [[String: Any]])
        XCTAssertEqual(vectors[0]["path"] as? String, "/tmp/a.gguf")
        XCTAssertEqual(vectors[0]["alpha"] as? Double, 0.5)
        XCTAssertEqual(vectors[1]["path"] as? String, "/tmp/b.gguf")
        XCTAssertNil(vectors[1]["alpha"], "an omitted alpha means the file's own")
    }

    // MARK: - Reload line

    func testReloadLine() {
        XCTAssertNil(GlpReload.none.notice)
        XCTAssertEqual(GlpReload.reloading.notice, "Saved. The model is reloading.")
    }

    func testDecodesAReloadUnderWay() throws {
        let json = """
        {"model":"qwen4","key":"qwen4","takes_vectors":true,"loaded":false,"loading":true,
        "default":{"id":"aa6c7b8c1bf0dc79","name":"glp-qwen4","layers":39,"first_layer":1,
        "last_layer":39,"alpha":2.0,"hook":"residual_stream_post_layer"},"vectors":[],"reload":"reloading"}
        """
        let state = try GlpModelState.decode(Data(json.utf8))
        XCTAssertEqual(state.reload, .reloading)
        XCTAssertFalse(state.loaded)
        XCTAssertTrue(state.loading)
        // Not resident, the default is the one its next load takes: shown as steering from now on.
        XCTAssertEqual(state.defaultVector?.alpha, 2.0)
    }

    // MARK: - Persistence

    func testChoiceSurvivesAChatSessionRoundTrip() throws {
        var session = ChatSession(title: "Steered")
        session.glp = .vector(id: vector.id!, alpha: 0.7)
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

    private func paths(_ requests: [GlpVectorRequest]) throws -> [String] {
        let body = GlpVectorList.body(model: "qwen4", vectors: requests)
        let vectors = try XCTUnwrap(body["vectors"] as? [[String: Any]])
        return vectors.compactMap { $0["path"] as? String }
    }
}
