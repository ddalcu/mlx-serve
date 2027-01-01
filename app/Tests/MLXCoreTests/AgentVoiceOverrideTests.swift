import XCTest
@testable import MLXCore

/// `ClonedVoiceSynthesizer`'s production `voice:` closure re-reads the saved
/// settings once per utterance — that per-utterance re-read is the seam a
/// per-agent voice hangs on, so an agent's voice applies from the very next
/// sentence with no restart and no new plumbing. The decision itself is pure.
final class AgentVoiceOverrideTests: XCTestCase {

    private func options(_ mutate: (inout ServerOptions) -> Void) -> ServerOptions {
        var o = ServerOptions()
        mutate(&o)
        return o
    }

    func testNoAgentVoiceReproducesTodaysSettingsBehavior() {
        XCTAssertNil(ActiveAgentVoice.neuralVoice(
            agent: nil, options: options { $0.voiceEngine = .system }))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(
            agent: nil, options: options { $0.voiceEngine = .kokoro; $0.kokoroVoice = "af_sky" }),
            .kokoro(voice: "af_sky"))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(
            agent: nil, options: options { $0.voiceEngine = .clone; $0.voiceClonePath = "/c.wav" }),
            .clone(clipPath: "/c.wav"))
    }

    @MainActor func testPhononSpeaksInThePickedVoice() throws {
        let global = options { $0.voiceEngine = .phonon; $0.phononVoice = "amy" }
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: nil, options: global), .phonon(voice: "amy"))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: .phonon("ben"), options: global), .phonon(voice: "ben"))
        let body = VoiceCloneTTS.requestBody(model: "phonon", text: "Hello", voice: .phonon(voice: "ben"))
        XCTAssertEqual(body["voice"] as? String, "ben")
        XCTAssertNil(body["ref_audio"])
        XCTAssertEqual(try JSONDecoder().decode(AgentVoice.self, from: JSONEncoder().encode(AgentVoice.phonon("ben"))), .phonon("ben"))
        XCTAssertEqual(try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(global)).phononVoice, "amy")
    }

    func testPhononSavedBeforeItHadVoicesKeepsItsDefault() throws {
        for saved in [#"{"engine":"phonon","value":"default"}"#, #"{"engine":"phonon"}"#] {
            XCTAssertEqual(try JSONDecoder().decode(AgentVoice.self, from: Data(saved.utf8)), .phonon("default"))
        }
        let options = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"voiceEngine":"phonon"}"#.utf8))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: nil, options: options), .phonon(voice: "default"))
    }

    func testSettingsOfferNoSystemVoiceAndASavedOneBecomesKokoro() throws {
        XCTAssertEqual(VoiceEngine.selectable, [.clone, .kokoro, .lfm3, .phonon, .customTTS])
        XCTAssertEqual(ServerOptions().voiceEngine, .kokoro)
        let saved = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"voiceEngine":"system"}"#.utf8))
        XCTAssertEqual(saved.voiceEngine, .kokoro)
        let legacy = try JSONDecoder().decode(ServerOptions.self, from: Data(#"{"voiceCloneEnabled":false}"#.utf8))
        XCTAssertEqual(legacy.voiceEngine, .kokoro)
    }

    func testBlankGlobalKokoroVoiceStillFallsBackToTheDefaultVoice() {
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(
            agent: nil, options: options { $0.voiceEngine = .kokoro; $0.kokoroVoice = "  " }),
            .kokoro(voice: "af_heart"))
    }

    func testCloneWithNoClipFallsBackToTheSystemVoice() {
        XCTAssertNil(ActiveAgentVoice.neuralVoice(
            agent: nil, options: options { $0.voiceEngine = .clone; $0.voiceClonePath = "" }))
    }

    func testAnAgentVoiceWinsOverTheGlobalSetting() {
        let global = options { $0.voiceEngine = .system }
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: .kokoro("af_bella"), options: global),
                       .kokoro(voice: "af_bella"))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: .clone("/mine.wav"), options: global),
                       .clone(clipPath: "/mine.wav"))
    }

    func testAnAgentPinnedToTheSystemVoiceOverridesAGlobalNeuralVoice() {
        // .system means "speak with the Apple synthesizer" — nil here is what the
        // synthesizer reads as "no neural voice", so it must NOT fall through to
        // the global Kokoro setting.
        let global = options { $0.voiceEngine = .kokoro; $0.kokoroVoice = "af_sky" }
        XCTAssertNil(ActiveAgentVoice.neuralVoice(agent: .system("com.apple.x"), options: global))
    }

    func testAnAgentVoiceWithAnEmptyValueDefersToTheGlobalSetting() {
        // A half-saved agent voice must not produce silence.
        let global = options { $0.voiceEngine = .kokoro; $0.kokoroVoice = "af_sky" }
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: .kokoro("  "), options: global),
                       .kokoro(voice: "af_sky"))
        XCTAssertEqual(ActiveAgentVoice.neuralVoice(agent: .clone(""), options: global),
                       .kokoro(voice: "af_sky"))
    }

    func testTheHolderIsReadableFromTheSynthesizersClosure() {
        // The closure is not main-actor bound, so the override lives behind a
        // lock rather than on AppState.
        ActiveAgentVoice.set(.kokoro("af_nicole"))
        XCTAssertEqual(ActiveAgentVoice.current, .kokoro("af_nicole"))
        ActiveAgentVoice.set(nil)
        XCTAssertNil(ActiveAgentVoice.current)
    }
}

extension AgentVoiceOverrideTests {
    @MainActor
    func testCustomSpeechUsesSavedSettingsAndAgentOverride() throws {
        let saved = Data(#"{"voiceEngine":"custom","customVoice":{"model":"local/mine","voice":" ryan ","instructions":"calm","language":"English","seed":0}}"#.utf8)
        let options = try JSONDecoder().decode(ServerOptions.self, from: saved)
        let restored = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(options))
        let selection = try XCTUnwrap(ActiveAgentVoice.neuralVoice(agent: nil, options: restored))
        for sentence in ["One.", "Two."] {
            let body = VoiceCloneTTS.requestBody(model: "local/mine", text: sentence, voice: selection)
            XCTAssertEqual(body as NSDictionary, ["model": "local/mine", "input": sentence,
                "voice": "ryan", "instructions": "calm", "language": "English", "seed": 0])
        }
        let data = Data(#"{"engine":"custom","custom":{"model":"local/other","voice":"  ","instructions":"","language":" "}}"#.utf8)
        let agent = try JSONDecoder().decode(AgentVoice.self, from: data)
        let persona = Agent(name: "Reader", systemPrompt: "", voice: agent)
        let decoded = try JSONDecoder().decode(Agent.self, from: JSONEncoder().encode(persona))
        let override = try XCTUnwrap(ActiveAgentVoice.neuralVoice(agent: decoded.resolvedVoice, options: restored))
        XCTAssertEqual(override.id, "local/other")
        XCTAssertEqual(VoiceCloneTTS.requestBody(model: override.id, text: "Hi", voice: override) as NSDictionary,
                       ["model": "local/other", "input": "Hi"])
    }
}
