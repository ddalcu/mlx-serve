import Combine
import XCTest
@testable import MLXCore

/// Drives the controller through a full turn with fake speech I/O: a finalized
/// transcript is submitted to a fake `TurnRunning`, the streamed answer is
/// sanitized + chunked + enqueued to TTS, and the mic reopens when the queue
/// drains. Also covers empty answers, barge-in, multi-message agent loops,
/// approval routing, and closing.
@MainActor
final class VoiceModeControllerTests: XCTestCase {

    // MARK: Fakes

    final class FakeRecognizer: SpeechRecognizing {
        var level: Float = 0
        var silenceTimeout: TimeInterval = 1.1
        var onSpeechStarted: (() -> Void)?
        var onFinalTranscript: ((String) -> Void)?
        var onUnrecognizedSpeech: (() -> Void)?
        var onError: ((String) -> Void)?
        var authorized = true
        /// When set, `preflight()` returns this verbatim (the speech-model-missing path); otherwise it derives from
        /// `authorized`.
        var preflightSnapshot: VoicePreflight.Snapshot?
        private(set) var startCount = 0
        private(set) var stopCount = 0
        /// Ordered log of mic lifecycle calls, so tests can assert a *clean*
        /// stop→start restart (a `start` while already started double-installs the
        /// real `AVAudioEngine` tap and wedges the UI).
        private(set) var events: [String] = []
        func requestAuthorization() async -> Bool { authorized }
        func preflight() async -> VoicePreflight.Snapshot {
            preflightSnapshot ?? VoicePreflight.Snapshot(micAuthorized: authorized, asrReady: true)
        }
        func start() { startCount += 1; events.append("start") }
        func stop() { stopCount += 1; events.append("stop") }
        /// The audio of the utterance being finalized (native voice sends it).
        var utterancePCM: [Float] = []
        var wantsWords: (() -> Bool)?
    }

    final class FakeSynth: SpeechSynthesizing {
        private(set) var enqueued: [String] = []
        private(set) var stopCount = 0
        private var pending = 0
        var voiceIdentifier: String?
        var isSpeaking: Bool { pending > 0 }
        var onQueueDrained: (() -> Void)?
        func enqueue(_ text: String) { enqueued.append(text); pending += 1 }
        func stop() { stopCount += 1; pending = 0 }
        func simulateDrain() { pending = 0; onQueueDrained?() }
    }

    final class FakeCue: LoadingCue {
        private(set) var active = false
        private(set) var startCount = 0
        func start() { if !active { startCount += 1 }; active = true }
        func stop() { active = false }
    }

    /// Deterministic follow-up timer — records the scheduled window and fires on
    /// command instead of waiting wall-clock.
    @MainActor
    final class FakeFollowUpTimer: FollowUpTimer {
        private(set) var scheduledSeconds: TimeInterval?
        private(set) var cancelCount = 0
        private var action: (() -> Void)?
        var isScheduled: Bool { action != nil }
        func schedule(after seconds: TimeInterval, _ action: @escaping () -> Void) {
            scheduledSeconds = seconds
            self.action = action
        }
        func cancel() { if action != nil { cancelCount += 1 }; action = nil }
        func fire() { let a = action; action = nil; a?() }
    }

    /// Records chime plays instead of emitting real audio.
    final class FakeWakeChime: WakeChime {
        private(set) var playCount = 0
        func play() { playCount += 1 }
    }

    /// Stands in for `ChatTurnEngine` — records every submitted turn and captures
    /// the approval closure so the suspend/resolve flow can be exercised directly.
    @MainActor
    final class FakeRunner: TurnRunning {
        struct Call {
            let sessionId: UUID
            let userText: String
            let config: ChatTurnEngine.TurnConfig
            var audio: [ChatAudio]? = nil
        }
        var isGenerating = false
        private(set) var calls: [Call] = []
        private(set) var lastApproval: ((APIClient.ToolCall) async -> Bool)?
        private(set) var stopCount = 0
        func runTurn(sessionId: UUID, userText: String, images: [ChatImage]?, videos: [ChatVideo]?, audio: [ChatAudio]?,
                     config: ChatTurnEngine.TurnConfig,
                     approval: @escaping (APIClient.ToolCall) async -> Bool) {
            calls.append(Call(sessionId: sessionId, userText: userText, config: config, audio: audio))
            lastApproval = approval
        }
        func stop() { stopCount += 1 }
    }

    private static let testVoices = [
        VoiceOption(id: "compact", name: "Sam", language: "en-US", quality: 1),
        VoiceOption(id: "premium", name: "Ava", language: "en-US", quality: 3),
    ]

    private func makeWithCue() -> (VoiceModeController, FakeRecognizer, FakeSynth, FakeCue) {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let cue = FakeCue()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn,
                                    voices: Self.testVoices, loadingCue: cue, chime: FakeWakeChime())
        c.requireWakeWord = false   // these tests exercise the turn pipeline, not the wake gate
        return (c, rec, syn, cue)
    }

    private func make() -> (VoiceModeController, FakeRecognizer, FakeSynth) {
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, loadingCue: FakeCue(), chime: FakeWakeChime())
        c.requireWakeWord = false
        return (c, rec, syn)
    }

    /// A controller wired to a fake runner + a fixed session id, mimicking what
    /// `bind(appState:)` does in production.
    private func makeRunnable() -> (VoiceModeController, FakeRecognizer, FakeSynth, FakeRunner, UUID) {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let runner = FakeRunner()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        c.requireWakeWord = false
        let sid = UUID()
        c.runner = runner
        c.turnContext = { (sid, nil) }
        return (c, rec, syn, runner, sid)
    }

    /// A wake-word-on controller with an injected fake timer, for exercising the
    /// follow-up ("continued conversation") window deterministically.
    private func makeTimed() -> (VoiceModeController, FakeRecognizer, FakeSynth, FakeRunner, FakeFollowUpTimer) {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let runner = FakeRunner(); let timer = FakeFollowUpTimer()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices,
                                    loadingCue: FakeCue(), followUpTimer: timer, chime: FakeWakeChime())
        c.requireWakeWord = true
        c.runner = runner
        c.turnContext = { (UUID(), nil) }
        return (c, rec, syn, runner, timer)
    }

    /// A wake-word-on controller that exposes its fake chime, for asserting the
    /// audible "Hey Loki" acknowledgement.
    private func makeChimed() -> (VoiceModeController, FakeRecognizer, FakeRunner, FakeWakeChime) {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let runner = FakeRunner(); let chime = FakeWakeChime()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: chime)
        c.requireWakeWord = true
        c.runner = runner
        c.turnContext = { (UUID(), nil) }
        return (c, rec, runner, chime)
    }

    private static func toolCall(_ name: String) -> APIClient.ToolCall {
        APIClient.ToolCall(id: "1", name: name, arguments: ["command": "ls"], rawArguments: "{\"command\":\"ls\"}")
    }

    /// begin() + simulate the user finishing an utterance, landing in `.thinking`.
    private func beginAndSubmit(_ c: VoiceModeController, _ rec: FakeRecognizer,
                                _ phrase: String = "hi") async {
        _ = await c.begin()
        rec.onFinalTranscript?(phrase)
    }

    // MARK: Tests

    func testBeginOpensListeningAndStartsMic() async {
        let (c, rec, _) = make()
        let ok = await c.begin()
        XCTAssertTrue(ok)
        XCTAssertEqual(c.state, .listening)
        XCTAssertEqual(rec.startCount, 1)
        XCTAssertNil(c.setupIssue, "a clean start clears any setup notice")
    }

    func testBeginSurfacesMicrophoneIssueWhenPermissionDenied() async {
        let (c, rec, _) = make()
        rec.authorized = false
        let ok = await c.begin()
        XCTAssertFalse(ok)
        XCTAssertEqual(c.setupIssue, .microphoneDenied, "denied permission → non-invasive notice, not a dead mic")
        XCTAssertEqual(rec.startCount, 0, "mic must NOT open when a prerequisite is missing")
    }

    func testBeginSurfacesTheSpeechModelIssueWhenQwen3ASRIsMissing() async {
        let (c, rec, _) = make()
        rec.preflightSnapshot = VoicePreflight.Snapshot(micAuthorized: true, asrReady: false)
        let ok = await c.begin()
        XCTAssertFalse(ok)
        XCTAssertEqual(c.setupIssue, .asrMissing)
        XCTAssertEqual(rec.startCount, 0, "no mic until there is something to transcribe it")
    }

    /// A cough or a door: the mic heard sound, the speech model heard no words. Back to listening, no notice.
    func testSoundWithNoWordsGoesBackToListening() async {
        let (c, rec, _) = make()
        _ = await c.begin()
        rec.onSpeechStarted?()
        XCTAssertEqual(c.state, .recognizing)
        rec.onUnrecognizedSpeech?()
        rec.onUnrecognizedSpeech?()
        XCTAssertEqual(c.state, .listening)
        XCTAssertNil(c.setupIssue)
        XCTAssertTrue(c.isActive)
    }

    func testEndClearsSetupIssue() async {
        let (c, rec, _) = make()
        rec.authorized = false
        _ = await c.begin()
        XCTAssertNotNil(c.setupIssue)
        c.end()
        XCTAssertNil(c.setupIssue)
    }

    func testBeginFailsWhenPermissionDenied() async {
        let (c, rec, _) = make()
        rec.authorized = false
        let ok = await c.begin()
        XCTAssertFalse(ok)
        // The pre-flight now reports the precise missing prerequisite (here, mic)
        // rather than a vague combined string.
        XCTAssertEqual(c.state, .error(VoicePreflight.shortMessage(for: .microphoneDenied)))
    }

    func testFinalTranscriptSubmitsVoiceTurnAndEntersThinking() async {
        let (c, rec, _, runner, sid) = makeRunnable()
        _ = await c.begin()
        rec.onFinalTranscript?("  hello there  ")
        XCTAssertEqual(c.state, .thinking)
        XCTAssertGreaterThanOrEqual(rec.stopCount, 1)        // mic off while thinking
        // The turn was handed to the runner exactly once, with the trimmed text,
        // the active session id, and a voice-style config.
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertEqual(runner.calls.first?.userText, "hello there")
        XCTAssertEqual(runner.calls.first?.sessionId, sid)
        XCTAssertEqual(runner.calls.first?.config.voiceStyle, true)
    }

    func testVoiceTurnConfigUsesVoiceScopedToggles() async {
        let (c, rec, _, runner, _) = makeRunnable()
        c.agentMode = true
        c.enableThinking = true
        c.mcpMode = true   // voice-scoped now (seeded from the launching chat session)
        _ = await c.begin()
        rec.onFinalTranscript?("do a thing")
        let config = runner.calls.first?.config
        XCTAssertEqual(config?.agentMode, true)
        XCTAssertEqual(config?.enableThinking, true)
        XCTAssertEqual(config?.mcpMode, true, "voice MCP comes from the controller, not the app-global")
        XCTAssertEqual(config?.voiceStyle, true)
    }

    func testStreamingAnswerIsSanitizedChunkedAndSpoken() async {
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec)

        c.observeAssistant(messageId: "A", content: "**Hello** there. How are you", generating: true)
        XCTAssertEqual(c.state, .speaking)
        XCTAssertEqual(syn.enqueued, ["Hello there."])       // markdown stripped, first sentence spoken

        c.observeAssistant(messageId: "A", content: "**Hello** there. How are you?", generating: false)
        XCTAssertEqual(syn.enqueued, ["Hello there.", "How are you?"])  // remainder flushed
        XCTAssertEqual(c.state, .speaking)                   // still speaking until queue drains

        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)                  // mic reopened for next turn
    }

    /// A controller whose chat model hears the recording itself (LFM3-Audio / Omni).
    private func makeHearing() -> (VoiceModeController, FakeRecognizer, FakeSynth, FakeRunner) {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let runner = FakeRunner()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        c.requireWakeWord = false
        c.runner = runner
        c.turnContext = { (UUID(), nil) }
        c.modelSpeaks = { true }
        return (c, rec, syn, runner)
    }

    /// The model hears the recording, tools or not, and the chosen voice reads its answer: one voice for every turn.
    func testAModelThatHearsGetsTheRecordingAndTheChosenVoiceReadsTheAnswer() async {
        for tools in [false, true] {
            let (c, rec, syn, runner) = makeHearing()
            c.agentMode = tools
            rec.utterancePCM = [0.25, -0.5]
            await beginAndSubmit(c, rec, "what is the capital of france")
            let call = runner.calls.last
            XCTAssertEqual(call?.userText, "", "the model hears the audio, not the transcript")
            let pcm = call?.audio?.first?.pcm ?? Data()
            XCTAssertEqual(pcm.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, [0.25, -0.5])
            c.observeAssistant(messageId: "A", content: "Paris.", generating: false)
            XCTAssertEqual(syn.enqueued, ["Paris."])
        }
    }

    // MARK: Chat-window voice (its own instance: no wake word, the tray yields the mic)

    func testChatWithMissingNemotronStartsOnlyWhenTheModelHearsAudioDirectly() async {
        for hears in [false, true] {
            let rec = FakeRecognizer()
            let c = VoiceModeController(recognizer: rec, synthesizer: FakeSynth(), voices: Self.testVoices,
                                        loadingCue: FakeCue(), chime: FakeWakeChime(), chatMode: true)
            c.modelSpeaks = { hears }
            let ready = VoicePreflight.asrReady(wantsWords: rec.wantsWords?() ?? true, onDisk: false)
            rec.preflightSnapshot = .init(micAuthorized: true, asrReady: ready, engine: .nemotron)
            let began = await c.begin()
            XCTAssertEqual(began, hears)
            XCTAssertEqual(c.setupIssue, hears ? nil : .nemotronMissing)
            XCTAssertEqual(rec.startCount, hears ? 1 : 0)
            c.end()
        }
    }

    func testChatVoiceNeedsNoWakeWord() async {
        let rec = FakeRecognizer(); let runner = FakeRunner()
        let c = VoiceModeController(recognizer: rec, synthesizer: FakeSynth(), voices: Self.testVoices,
                                    loadingCue: FakeCue(), chime: FakeWakeChime(), chatMode: true)
        c.requireWakeWord = true
        c.runner = runner
        c.turnContext = { (UUID(), nil) }
        await beginAndSubmit(c, rec, "what time is it")
        XCTAssertEqual(runner.calls.last?.userText, "what time is it")
    }

    func testChatVoiceNeverAsksForTheWakeWord() {
        let c = VoiceModeController(recognizer: FakeRecognizer(), synthesizer: FakeSynth(), voices: Self.testVoices,
                                    loadingCue: FakeCue(), chime: FakeWakeChime(), chatMode: true)
        c.requireWakeWord = true
        XCTAssertEqual(c.listeningPrompt, "Listening…")
    }

    /// The chat window's voice takes the tab's toggles at every turn, as a typed message does: Tools switched on
    /// after Voice started is on for the next spoken turn.
    func testChatVoiceReadsTheTabsTogglesEveryTurn() {
        var s = ChatSession(title: "t")
        s.mode = .chat
        XCTAssertFalse(VoiceModeController.chatToggles(s).tools)
        s.mode = .agent
        s.useMCP = true
        s.enableThinking = true
        s.reasoningEffort = .high
        let t = VoiceModeController.chatToggles(s)
        XCTAssertTrue(t.tools && t.mcp && t.thinking)
        XCTAssertEqual(t.effort, .high)
    }

    func testChatVoiceStartsInTheSessionItWasTurnedOnIn() async {
        let (c, _, _, _, _) = makeRunnable()
        let tab = UUID()
        _ = await c.begin(session: tab)
        XCTAssertEqual(c.boundSessionId, tab)
    }

    /// The tray stays on while the chat window has the mic: it stops listening, and listens again after.
    func testTheTrayYieldsTheMicWithoutTurningOff() async {
        let (c, rec, _) = make()
        _ = await c.begin()
        XCTAssertEqual(rec.events.last, "start")
        c.yieldMicrophone(true)
        XCTAssertEqual(rec.events.last, "stop")
        XCTAssertTrue(c.isActive)
        XCTAssertEqual(c.state, .listening)
        c.yieldMicrophone(false)
        XCTAssertEqual(rec.events.last, "start")
        XCTAssertTrue(c.isActive)
    }

    func testATrayTurnedOnWhileTheChatHasTheMicDoesNotListen() async {
        let (c, rec, _) = make()
        c.yieldMicrophone(true)
        let ok = await c.begin()
        XCTAssertTrue(ok)
        XCTAssertTrue(c.isActive)
        XCTAssertEqual(rec.startCount, 0)
    }

    func testSessionRepublishAfterStreamEndsDoesNotRespeakTheAnswer() async {
        // The Combine feed re-fires on ANY chatSessions publish (another surface
        // touching a session, auto-title, …). When one lands after the stream
        // ended but before the queue drains — state still `.speaking`, same
        // message — the answer must not be enqueued a second time. Live bug:
        // the whole response was spoken twice.
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec)
        c.observeAssistant(messageId: "A", content: "One. Two. Done", generating: true)
        c.observeAssistant(messageId: "A", content: "One. Two. Done", generating: false)
        let spoken = syn.enqueued
        XCTAssertEqual(c.state, .speaking)                   // queue not drained yet

        c.observeAssistant(messageId: "A", content: "One. Two. Done", generating: false)
        XCTAssertEqual(syn.enqueued, spoken, "a republish of the finished answer must not re-speak it")

        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
    }

    func testStaleSessionRepublishAtTurnStartDoesNotReplayThePreviousAnswer() async {
        // Issue #119: hands-free voice left ON re-read the previous reply before
        // every new one. The engine publishes "turn active" BEFORE the user
        // message lands in the session, so the Combine feed fires while the
        // trailing message is still the last turn's answer — state `.thinking` —
        // and the controller adopted it as a brand-new message and spoke all of
        // it. Whatever is trailing at submit time is history, never voiced.
        let (c, rec, syn, _, _) = makeRunnable()
        var trailing: AnyHashable?
        c.alreadyHeardMessage = { _ in trailing }
        _ = await c.begin()

        // Turn 1: answer A spoken once, turn finishes cleanly.
        rec.onFinalTranscript?("what time is it")
        c.observeAssistant(messageId: "A", content: "It is noon. ", generating: true)
        c.observeAssistant(messageId: "A", content: "It is noon. ", generating: false)
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
        XCTAssertEqual(syn.enqueued, ["It is noon."])

        // Turn 2 submitted; the stale republish fires with A still trailing and
        // the turn already flagged active. A must not be spoken again.
        trailing = "A"
        rec.onFinalTranscript?("and the date")
        c.observeAssistant(messageId: "A", content: "It is noon. ", generating: true)
        XCTAssertEqual(syn.enqueued, ["It is noon."],
                       "the previous turn's answer must not be re-voiced")

        // The real answer B streams and is spoken normally.
        c.observeAssistant(messageId: "B", content: "August second. ", generating: true)
        c.observeAssistant(messageId: "B", content: "August second. ", generating: false)
        XCTAssertEqual(syn.enqueued, ["It is noon.", "August second."])
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
    }

    func testFirstVoiceTurnInAnExistingChatDoesNotReplayItsLastAnswer() async {
        // Same class, other entry: voice enabled in a chat that already ends
        // with a (typed) assistant answer. The first spoken turn must not read
        // that old answer back before its own.
        let (c, rec, syn, _, _) = makeRunnable()
        c.alreadyHeardMessage = { _ in "old" }
        _ = await c.begin()
        rec.onFinalTranscript?("hello")
        c.observeAssistant(messageId: "old", content: "Typed answer from earlier. ", generating: true)
        XCTAssertTrue(syn.enqueued.isEmpty, "pre-existing history must not be voiced")
        c.observeAssistant(messageId: "B", content: "Hi there. ", generating: false)
        XCTAssertEqual(syn.enqueued, ["Hi there."])
    }

    func testReasoningIsNeverSpoken() async {
        // The controller only ever receives visible `content`; thinking text is a
        // separate field upstream and never routed here.
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec)
        c.observeAssistant(messageId: "A", content: "Answer is two. ", generating: false)
        XCTAssertEqual(syn.enqueued, ["Answer is two."])
    }

    func testEmptyAnswerReopensListeningWithoutSpeaking() async {
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec)
        c.observeAssistant(messageId: "A", content: "", generating: false)
        XCTAssertTrue(syn.enqueued.isEmpty)
        XCTAssertEqual(c.state, .listening)
    }

    func testBargeInStopsSpeakingAndListens() async {
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec)
        c.observeAssistant(messageId: "A", content: "One. Two. ", generating: true)
        XCTAssertEqual(c.state, .speaking)
        c.bargeIn()
        XCTAssertEqual(syn.stopCount, 1)
        XCTAssertEqual(c.state, .listening)
    }

    func testBargeInWhileRecognizingReleasesMicBeforeReopening() async {
        // Repro for the tray freeze: toggle voice on → make a noise (VAD trips
        // `.speechStarted`) → state `.recognizing` with the mic STILL live (no
        // final transcript, so nothing stopped it) → click Stop. Barge-in must
        // release the mic *before* reopening it; restarting a live recognizer
        // re-installs the `AVAudioEngine` input tap and wedges the main thread
        // (the "tray buttons dead, dropdown still works" freeze). No LLM involved.
        let (c, rec, syn) = make()
        _ = await c.begin()                 // → .listening, mic started
        rec.onSpeechStarted?()              // a noise trips VAD
        XCTAssertEqual(c.state, .recognizing)
        XCTAssertTrue(c.canInterrupt)       // Stop is enabled

        let startsBefore = rec.startCount
        let stopsBefore = rec.stopCount
        c.bargeIn()                         // user clicks Stop

        XCTAssertEqual(c.state, .listening)
        XCTAssertEqual(syn.stopCount, 1)
        // The live mic must be torn down and reopened — a clean stop→start cycle,
        // never a bare second start on the running engine.
        XCTAssertEqual(rec.stopCount, stopsBefore + 1, "mic must be released on barge-in")
        XCTAssertEqual(rec.startCount, startsBefore + 1, "mic must be reopened to keep listening")
        XCTAssertEqual(Array(rec.events.suffix(2)), ["stop", "start"],
                       "restart must stop the live mic first, then start")
    }

    func testStopWhileSpeakingHaltsGenerationAndSpeechThenListens() async {
        // The tray "Stop" control: the model is reading a long answer aloud and
        // the user wants to move on. Cutting it off must halt the underlying
        // generation too (not just the TTS) so a long stream / agent loop can't
        // keep feeding new sentences, and the mic must reopen.
        let (c, rec, syn, runner, _) = makeRunnable()
        _ = await c.begin()
        rec.onFinalTranscript?("tell me a long story")
        c.observeAssistant(messageId: "A", content: "Once upon a time. ", generating: true)
        XCTAssertEqual(c.state, .speaking)

        c.bargeIn()

        XCTAssertEqual(runner.stopCount, 1)     // generation halted
        XCTAssertEqual(syn.stopCount, 1)        // speech silenced
        XCTAssertEqual(c.state, .listening)     // mic reopened
    }

    func testStopWhileThinkingHaltsGenerationAndListens() async {
        // Same control, but pressed before any audio — the model is still
        // generating (state `.thinking`). Must stop generation and return to
        // listening rather than hang on "Thinking…".
        let (c, rec, _, runner, _) = makeRunnable()
        _ = await c.begin()
        rec.onFinalTranscript?("think very hard about this")
        XCTAssertEqual(c.state, .thinking)

        c.bargeIn()

        XCTAssertEqual(runner.stopCount, 1)
        XCTAssertEqual(c.state, .listening)
    }

    func testCanInterruptReflectsInFlightAnswer() async {
        let (c, rec, _, _, _) = makeRunnable()
        _ = await c.begin()
        XCTAssertFalse(c.canInterrupt)          // listening — nothing to stop
        rec.onFinalTranscript?("hi")
        XCTAssertTrue(c.canInterrupt)           // thinking — a turn to cut off
        c.bargeIn()
        XCTAssertFalse(c.canInterrupt)          // back to listening
    }

    func testAgentLoopMultiMessageDoesNotFinishEarly() async {
        // An agent turn appends several assistant messages; an intermediate
        // message finishing must NOT end the turn — only `generating` going false
        // does. Each new message is chunked fresh.
        let (c, rec, syn) = make()
        await beginAndSubmit(c, rec, "list my files")

        c.observeAssistant(messageId: "tool1", content: "", generating: true)        // tool-call placeholder
        XCTAssertEqual(c.state, .thinking)                                           // nothing spoken yet
        c.observeAssistant(messageId: "tool1", content: "Checking. ", generating: true)
        XCTAssertEqual(syn.enqueued, [])                                             // last sentence buffered (may grow)
        XCTAssertEqual(c.state, .speaking)

        // New message → previous tail is flushed, new message chunked fresh.
        c.observeAssistant(messageId: "final", content: "You have three files. ", generating: true)
        XCTAssertEqual(syn.enqueued, ["Checking."])
        XCTAssertEqual(c.state, .speaking)                                           // still going, not finished

        c.observeAssistant(messageId: "final", content: "You have three files. ", generating: false)
        XCTAssertEqual(syn.enqueued, ["Checking.", "You have three files."])         // flushed, no double-speak
        XCTAssertEqual(c.state, .speaking)                                           // waiting on drain
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
    }

    func testEndReturnsToIdleAndStopsEverything() async {
        let (c, rec, syn) = make()
        _ = await c.begin()
        c.end()
        XCTAssertEqual(c.state, .idle)
        XCTAssertGreaterThanOrEqual(rec.stopCount, 1)
        XCTAssertGreaterThanOrEqual(syn.stopCount, 1)
    }

    // MARK: Wake word

    func testWakeWordDefaultsOn() {
        // A fresh controller with no stored preference requires the wake word.
        UserDefaults.standard.removeObject(forKey: "voiceModeRequireWakeWord")
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        XCTAssertTrue(c.requireWakeWord)
    }

    func testWakeWordIgnoresUtteranceWithoutPhrase() async {
        let (c, rec, _, runner, _) = makeRunnable()
        c.requireWakeWord = true
        _ = await c.begin()
        let stopsAfterBegin = rec.stopCount
        rec.onFinalTranscript?("what's the weather today")
        XCTAssertTrue(runner.calls.isEmpty)                   // not addressed to the assistant
        XCTAssertEqual(c.state, .listening)                  // kept listening
        XCTAssertEqual(rec.stopCount, stopsAfterBegin)       // mic was never cut
    }

    func testWakeWordPrefixSubmitsStrippedQuery() async {
        let (c, rec, _, runner, sid) = makeRunnable()
        c.requireWakeWord = true
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki, what's the weather?")
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertEqual(runner.calls.first?.userText, "what's the weather?")   // wake word stripped
        XCTAssertEqual(runner.calls.first?.sessionId, sid)
        XCTAssertEqual(c.state, .thinking)
    }

    func testBareWakePhraseArmsNextUtterance() async {
        let (c, rec, _, runner, _) = makeRunnable()
        c.requireWakeWord = true
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                   // just the wake word, no command
        XCTAssertTrue(runner.calls.isEmpty)                  // nothing submitted yet
        XCTAssertTrue(c.awaitingWakeQuery)
        XCTAssertEqual(c.state, .listening)
        rec.onFinalTranscript?("what time is it")            // no wake word needed now
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertEqual(runner.calls.first?.userText, "what time is it")
        XCTAssertFalse(c.awaitingWakeQuery)
        XCTAssertEqual(c.state, .thinking)
    }

    func testWakeWordOffSubmitsEverything() async {
        let (c, rec, _, runner, _) = makeRunnable()
        c.requireWakeWord = false
        _ = await c.begin()
        rec.onFinalTranscript?("just do it")
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertEqual(runner.calls.first?.userText, "just do it")
    }

    func testTurningOffWakeWordClearsArming() async {
        let (c, rec, _, _, _) = makeRunnable()
        c.requireWakeWord = true
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")
        XCTAssertTrue(c.awaitingWakeQuery)
        c.requireWakeWord = false                            // toggled off mid-session
        XCTAssertFalse(c.awaitingWakeQuery)                  // no stale arm left behind
    }

    // MARK: Wake chime

    func testWakeWordPlaysChime() async {
        let (c, rec, _, chime) = makeChimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki, what's the weather?")   // inline wake word
        XCTAssertEqual(chime.playCount, 1)
    }

    func testBareWakeWordPlaysChime() async {
        let (c, rec, _, chime) = makeChimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                        // bare wake word
        XCTAssertEqual(chime.playCount, 1)
    }

    func testNonWakeUtteranceDoesNotChime() async {
        let (c, rec, _, chime) = makeChimed()
        _ = await c.begin()
        rec.onFinalTranscript?("what's the weather today")        // not addressed → no chime
        XCTAssertEqual(chime.playCount, 0)
    }

    func testFollowUpUtteranceDoesNotChime() async {
        // Speaking inside the follow-up window needs no wake word, so it must not
        // re-chime — only an actual "Hey Loki" does.
        let (c, rec, _, chime) = makeChimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                        // chime #1
        XCTAssertEqual(chime.playCount, 1)
        rec.onFinalTranscript?("what time is it")                 // follow-up, no wake word
        XCTAssertEqual(chime.playCount, 1)                        // still 1
    }

    // MARK: Spoken-message filtering

    func testIsSpeakableSkipsAgentSummaries() {
        let answer = ChatMessage(role: .assistant, content: "It's sunny.")
        XCTAssertTrue(VoiceModeController.isSpeakable(answer))

        var summary = ChatMessage(role: .assistant, content: "**shell**(command: date)")
        summary.isAgentSummary = true
        XCTAssertFalse(VoiceModeController.isSpeakable(summary))   // never read tool cards aloud

        let userMsg = ChatMessage(role: .user, content: "hi")
        XCTAssertFalse(VoiceModeController.isSpeakable(userMsg))
        let toolMsg = ChatMessage(role: .system, content: "Thu Jun 4 …")
        XCTAssertFalse(VoiceModeController.isSpeakable(toolMsg))
    }

    func testMessageToVoiceDoesNotRevoicePreviousAnswer() {
        // New turn just started: previous answer is followed by the new user
        // question. The synthesizer must find NOTHING to speak — otherwise it
        // re-reads the prior answer ("it repeats the time before answering").
        let prev = ChatMessage(role: .assistant, content: "It is 3:20 PM.")
        let newUser = ChatMessage(role: .user, content: "what's the weather")
        XCTAssertNil(VoiceModeController.messageToVoice(in: [prev, newUser]))
    }

    func testMessageToVoiceSkipsTrailingToolSummary() {
        // Mid agent loop the last entry is a tool-call/result card — skip it so
        // it isn't read aloud, and don't reach back to an earlier answer either.
        let answer = ChatMessage(role: .assistant, content: "Working on it.")
        var summary = ChatMessage(role: .assistant, content: "**shell** → Thu Jun 4 …")
        summary.isAgentSummary = true
        XCTAssertNil(VoiceModeController.messageToVoice(in: [answer, summary]))
    }

    func testMessageToVoiceReturnsTrailingAnswer() {
        let answer = ChatMessage(role: .assistant, content: "It's sunny.")
        let msgs = [ChatMessage(role: .user, content: "weather?"), answer]
        XCTAssertEqual(VoiceModeController.messageToVoice(in: msgs)?.content, "It's sunny.")
    }

    // MARK: Follow-up window (continued conversation)

    func testCompletedTurnOpensFollowUpWindow() async {
        let (c, rec, syn, runner, timer) = makeTimed()
        _ = await c.begin()
        // First turn still needs the wake word.
        rec.onFinalTranscript?("Hey Loki, what's the weather?")
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertFalse(c.awaitingWakeQuery)                  // mid-turn, window closed
        // Assistant answers and the TTS queue drains → turn complete.
        c.observeAssistant(messageId: "A", content: "Sunny today.", generating: false)
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
        XCTAssertTrue(c.awaitingWakeQuery)                   // follow-up window now open
        XCTAssertTrue(timer.isScheduled)
        XCTAssertEqual(timer.scheduledSeconds, c.followUpWindow)
        // A follow-up needs no wake word.
        rec.onFinalTranscript?("and tomorrow?")
        XCTAssertEqual(runner.calls.count, 2)
        XCTAssertEqual(runner.calls.last?.userText, "and tomorrow?")
    }

    func testFollowUpWindowExpiryRequiresWakeWordAgain() async {
        let (c, rec, _, runner, timer) = makeTimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                   // bare phrase opens the window
        XCTAssertTrue(c.awaitingWakeQuery)
        XCTAssertTrue(timer.isScheduled)
        timer.fire()                                         // window elapses in silence
        XCTAssertFalse(c.awaitingWakeQuery)
        rec.onFinalTranscript?("what's the weather")         // no wake word → ignored again
        XCTAssertTrue(runner.calls.isEmpty)
        XCTAssertEqual(c.state, .listening)
    }

    func testSpeakingInsideWindowFreezesExpiryTimer() async {
        let (c, rec, _, runner, timer) = makeTimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                   // window open, timer armed
        XCTAssertTrue(timer.isScheduled)
        rec.onSpeechStarted?()                               // user begins the follow-up
        XCTAssertFalse(timer.isScheduled)                    // timer frozen so it can't expire mid-sentence
        XCTAssertTrue(c.awaitingWakeQuery)                   // still armed → utterance accepted
        rec.onFinalTranscript?("set a timer for five minutes")
        XCTAssertEqual(runner.calls.count, 1)
        XCTAssertEqual(runner.calls.first?.userText, "set a timer for five minutes")
    }

    func testSubmittingAQueryCancelsTheWindowTimer() async {
        let (c, rec, _, _, timer) = makeTimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")                   // arm
        XCTAssertTrue(timer.isScheduled)
        rec.onFinalTranscript?("do the thing")               // consumed as the query
        XCTAssertFalse(timer.isScheduled)                    // entering the turn closed the window
    }

    func testEndCancelsFollowUpWindow() async {
        let (c, rec, _, _, timer) = makeTimed()
        _ = await c.begin()
        rec.onFinalTranscript?("Hey Loki")
        XCTAssertTrue(timer.isScheduled)
        c.end()
        XCTAssertFalse(timer.isScheduled)
        XCTAssertFalse(c.awaitingWakeQuery)
    }

    // MARK: Server lifecycle

    func testServerStoppingEndsActiveVoice() async {
        // The tray toggle binds to `isActive`; stopping the server must flip it
        // off (and release the mic/synth) instead of leaving voice hot.
        let (c, rec, syn) = make()
        _ = await c.begin()
        XCTAssertTrue(c.isActive)
        c.serverStatusChanged(serverRunning: false)           // user hit Stop
        XCTAssertFalse(c.isActive)                            // toggle flips off
        XCTAssertEqual(c.state, .idle)
        XCTAssertGreaterThanOrEqual(rec.stopCount, 1)         // mic released
        XCTAssertGreaterThanOrEqual(syn.stopCount, 1)         // speech stopped
    }

    func testServerStoppingIsNoOpWhenVoiceInactive() {
        // Server stopping while voice was never started must not spin anything up.
        let (c, rec, _) = make()
        XCTAssertFalse(c.isActive)
        c.serverStatusChanged(serverRunning: false)
        XCTAssertFalse(c.isActive)
        XCTAssertEqual(c.state, .idle)
        XCTAssertEqual(rec.stopCount, 0)                      // mic never touched
    }

    func testServerRunningLeavesActiveVoiceUntouched() async {
        // A health tick reporting "running" must not interrupt an active session.
        let (c, _, _) = make()
        _ = await c.begin()
        c.serverStatusChanged(serverRunning: true)
        XCTAssertTrue(c.isActive)
        XCTAssertEqual(c.state, .listening)
    }

    func testUpdatesIgnoredWhenNotInAResponse() async {
        let (c, _, syn) = make()
        _ = await c.begin()
        c.observeAssistant(messageId: "A", content: "ghost. ", generating: true)
        XCTAssertTrue(syn.enqueued.isEmpty)
        XCTAssertEqual(c.state, .listening)
    }

    func testMuteStopsMicAndUnmuteRestarts() async {
        let (c, rec, _) = make()
        _ = await c.begin()
        let startsAfterBegin = rec.startCount
        c.toggleMute()
        XCTAssertTrue(c.isMuted)
        XCTAssertGreaterThanOrEqual(rec.stopCount, 1)
        c.toggleMute()
        XCTAssertFalse(c.isMuted)
        XCTAssertEqual(rec.startCount, startsAfterBegin + 1)  // restarted on unmute
    }

    // MARK: Voice selection

    func testDefaultsToHighestQualityVoice() {
        UserDefaults.standard.removeObject(forKey: "voiceModeVoiceId")
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        XCTAssertEqual(c.selectedVoiceId, "premium")          // not the robotic compact voice
        XCTAssertEqual(syn.voiceIdentifier, "premium")
        XCTAssertEqual(c.availableVoices.first?.id, "premium")
    }

    func testSelectVoiceAppliesAndPersists() {
        UserDefaults.standard.removeObject(forKey: "voiceModeVoiceId")
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        c.selectVoice("compact")
        XCTAssertEqual(c.selectedVoiceId, "compact")
        XCTAssertEqual(syn.voiceIdentifier, "compact")
        XCTAssertEqual(UserDefaults.standard.string(forKey: "voiceModeVoiceId"), "compact")
    }

    func testPreviewPausesMicAndResumesOnDrain() async {
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        _ = await c.begin()                                   // listening
        let startsBefore = rec.startCount
        let stopsBefore = rec.stopCount
        c.previewVoice()
        XCTAssertEqual(rec.stopCount, stopsBefore + 1)        // mic paused for the sample
        XCTAssertFalse(syn.enqueued.isEmpty)
        syn.simulateDrain()
        XCTAssertEqual(rec.startCount, startsBefore + 1)      // mic resumed
        XCTAssertEqual(c.state, .listening)
    }

    func testVoiceSilenceTimeoutTracksSettingsDuringConversation() {
        final class Settings {
            @Published var options = ServerOptions()
        }
        let settings = Settings()
        let rec = ServerSpeechRecognizer()
        let controller = VoiceModeController(recognizer: rec, synthesizer: FakeSynth(),
                                             voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        settings.options.voiceSilenceTimeout = 2.5
        controller.bindVoiceSettings(settings.$options)
        func endsTurn(after silence: TimeInterval) -> Bool {
            VoiceActivity.shouldFinalize(silenceElapsed: silence, silenceTimeout: rec.silenceTimeout,
                                         speechElapsed: 4, maxUtterance: rec.maxUtterance)
        }
        XCTAssertFalse(endsTurn(after: 2))
        XCTAssertTrue(endsTurn(after: 2.5))
        settings.options.voiceSilenceTimeout = 1.1
        XCTAssertTrue(endsTurn(after: 1.1))
    }

    // MARK: Loading cue

    func testLoadingCuePlaysWhileThinking() async {
        let (c, rec, _, cue) = makeWithCue()
        _ = await c.begin()
        XCTAssertFalse(cue.active)              // listening → quiet
        rec.onFinalTranscript?("hi")
        XCTAssertEqual(c.state, .thinking)
        XCTAssertTrue(cue.active)               // model is working, nothing spoken yet
    }

    func testLoadingCueStopsWhileSpeaking() async {
        let (c, rec, syn, cue) = makeWithCue()
        _ = await c.begin()
        rec.onFinalTranscript?("hi")
        c.observeAssistant(messageId: "A", content: "Here we go. More. ", generating: true)
        XCTAssertEqual(c.state, .speaking)
        XCTAssertTrue(syn.isSpeaking)
        XCTAssertFalse(cue.active)              // TTS is talking → no cue
    }

    func testLoadingCueResumesInToolWaitGap() async {
        let (c, rec, syn, cue) = makeWithCue()
        _ = await c.begin()
        rec.onFinalTranscript?("do a thing")
        c.observeAssistant(messageId: "A", content: "On it. Next. ", generating: true)
        XCTAssertFalse(cue.active)
        syn.simulateDrain()                     // queue empties but generation continues
        XCTAssertEqual(c.state, .speaking)
        XCTAssertTrue(cue.active)               // waiting on more / a tool call → cue resumes
    }

    func testLoadingCueOffAfterTurnAndOnEnd() async {
        let (c, rec, syn, cue) = makeWithCue()
        _ = await c.begin()
        rec.onFinalTranscript?("hi")
        c.observeAssistant(messageId: "A", content: "Done. ", generating: false)
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
        XCTAssertFalse(cue.active)
        c.end()
        XCTAssertFalse(cue.active)
    }

    func testThinkingSoundOffKeepsLoadingCueSilentDuringThinkingAndToolWait() async {
        let (c, rec, syn, cue) = makeWithCue()
        c.thinkingSoundEnabled = false
        _ = await c.begin()
        rec.onFinalTranscript?("do a thing")
        XCTAssertEqual(c.state, .thinking)
        XCTAssertFalse(cue.active)
        XCTAssertEqual(cue.startCount, 0)

        c.observeAssistant(messageId: "A", content: "On it. Next. ", generating: true)
        syn.simulateDrain()                     // tool-wait gap while still generating
        XCTAssertEqual(c.state, .speaking)
        XCTAssertFalse(cue.active)
        XCTAssertEqual(cue.startCount, 0)
    }

    func testThinkingSoundOffNeverBuildsSystemLoadingCueEngine() async {
        let rec = FakeRecognizer(); let syn = FakeSynth(); let cue = SystemLoadingCue()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices,
                                    loadingCue: cue, chime: FakeWakeChime())
        c.requireWakeWord = false
        c.thinkingSoundEnabled = false
        _ = await c.begin()
        rec.onFinalTranscript?("hi")
        XCTAssertEqual(c.state, .thinking)
        XCTAssertNil(cue.engine)
        c.end()
        XCTAssertNil(cue.engine)
    }

    func testTogglingThinkingSoundMidTurnStopsAndResumesCueImmediately() async {
        let (c, rec, syn, cue) = makeWithCue()
        _ = await c.begin()
        rec.onFinalTranscript?("hi")
        XCTAssertTrue(cue.active)

        c.thinkingSoundEnabled = false
        XCTAssertFalse(cue.active)              // muting mid-thought stops the cue immediately

        c.thinkingSoundEnabled = true
        XCTAssertTrue(cue.active)               // unmuting mid-thought resumes immediately

        // While TTS is actively speaking, toggling never starts the cue.
        c.observeAssistant(messageId: "A", content: "On it. Next. ", generating: true)
        XCTAssertEqual(c.state, .speaking)
        XCTAssertTrue(syn.isSpeaking)
        XCTAssertFalse(cue.active)
        c.thinkingSoundEnabled = false
        c.thinkingSoundEnabled = true
        XCTAssertFalse(cue.active)

        // In a mid-turn tool-wait gap (drained, still generating), toggling stops and resumes immediately.
        syn.simulateDrain()
        XCTAssertTrue(cue.active)
        c.thinkingSoundEnabled = false
        XCTAssertFalse(cue.active)
        c.thinkingSoundEnabled = true
        XCTAssertTrue(cue.active)

        c.observeAssistant(messageId: "A", content: "On it. Next. Done. ", generating: false)
        syn.simulateDrain()
        XCTAssertEqual(c.state, .listening)
        XCTAssertFalse(cue.active)
        c.thinkingSoundEnabled = false
        c.thinkingSoundEnabled = true
        XCTAssertFalse(cue.active)              // never starts when not busy
    }

    func testSelectingVoiceWhileSpeakingDoesNotPreview() async {
        let rec = FakeRecognizer(); let syn = FakeSynth()
        let c = VoiceModeController(recognizer: rec, synthesizer: syn, voices: Self.testVoices, loadingCue: FakeCue(), chime: FakeWakeChime())
        c.requireWakeWord = false
        _ = await c.begin()
        rec.onFinalTranscript?("hi")
        c.observeAssistant(messageId: "A", content: "Hello there. More text. ", generating: true)
        XCTAssertEqual(c.state, .speaking)
        let enqueuedBefore = syn.enqueued.count
        c.selectVoice("compact")
        XCTAssertEqual(syn.voiceIdentifier, "compact")
        XCTAssertEqual(syn.enqueued.count, enqueuedBefore)    // no preview interrupting the answer
    }

    // MARK: Tool approval routing

    func testVoiceAgentAsksEveryTimeAfterAllowAll() async throws {
        let (c, rec, _, runner, _) = makeRunnable()
        defer { c.end() }
        let call = APIClient.ToolCall(id: "1", name: "readFile", arguments: [:], rawArguments: "{}")
        c.autoApproveTools = false
        var prompts = 0
        let cards = c.$pendingApproval.compactMap { $0 }.sink { _ in
            prompts += 1
            Task { @MainActor in
                if c.autoApproveTools { c.resolve(.deny) }
                else { c.resolve(.allow, allowAll: true) }
            }
        }
        defer { cards.cancel() }
        let first = await c.approvalDecision(for: call)
        XCTAssertTrue(first)
        XCTAssertTrue(c.autoApproveTools)

        let agent = Agent(name: "Reviewer", systemPrompt: "", capabilities: .init(tools: true),
                          autoApproveTools: false)
        c.resolveTurn = { AgentResolution.resolve(agent: agent, defaults: .init(autoApprove: true)) }
        await beginAndSubmit(c, rec)
        let config = try XCTUnwrap(runner.calls.last?.config)
        XCTAssertTrue(config.agentMode)
        XCTAssertFalse(config.autoApprove)
        let approve = try XCTUnwrap(runner.lastApproval)
        let allowed = await approve(call)
        XCTAssertEqual(prompts, 2)
        XCTAssertFalse(allowed)
        XCTAssertNil(c.pendingApproval)
        XCTAssertTrue(c.autoApproveTools)
    }

    func testHandsFreeApprovalExpiresWhenVoiceEnds() async throws {
        // Exercise both the inherited tray default and an agent that opts in
        // when the tray itself would ask.
        for inherited in [true, false] {
            let (c, rec, _, runner, _) = makeRunnable()
            defer { c.end() }
            c.autoApproveTools = inherited
            let agent = Agent(name: "Assistant", systemPrompt: "", capabilities: .init(tools: true),
                              autoApproveTools: inherited ? nil : true)
            c.resolveTurn = { AgentResolution.resolve(agent: agent, defaults: .init(autoApprove: inherited)) }
            let cards = c.$pendingApproval.compactMap { $0 }.sink { req in
                XCTFail("Hands-free approval unexpectedly prompted")
                Task { @MainActor in c.resolve(.deny, requestID: req.id) }
            }
            defer { cards.cancel() }
            await beginAndSubmit(c, rec)
            let config = try XCTUnwrap(runner.calls.last?.config)
            XCTAssertTrue(config.agentMode)
            XCTAssertFalse(config.autoApprove, "The engine would bypass the voice turn guard")
            let approve = try XCTUnwrap(runner.lastApproval)
            let call = Self.toolCall("readFile")
            let active = await approve(call)
            XCTAssertTrue(active)
            c.end()
            let ended = await approve(call)
            XCTAssertFalse(ended)
            await beginAndSubmit(c, rec)
            let stale = await approve(call)
            XCTAssertFalse(stale)
        }
    }

    func testVoiceApprovalExpiresOnRestartEvenInSameChat() async throws {
        let (c, rec, _, runner, _) = makeRunnable()
        defer { c.end() }
        c.agentMode = true
        c.autoApproveTools = false
        await beginAndSubmit(c, rec)
        let old = try XCTUnwrap(runner.lastApproval)
        c.end()
        await beginAndSubmit(c, rec)
        let current = try XCTUnwrap(runner.lastApproval)
        c.autoApproveTools = true
        let stale = await old(Self.toolCall("readFile"))
        XCTAssertFalse(stale)
        c.bargeIn()
        let interrupted = await current(Self.toolCall("readFile"))
        XCTAssertFalse(interrupted)
        XCTAssertNil(c.pendingApproval)
    }

    func testVoiceEndBeforeApprovalResumesDeniesCall() async throws {
        let (c, rec, _, runner, _) = makeRunnable()
        c.agentMode = true
        c.autoApproveTools = false
        await beginAndSubmit(c, rec)
        let approve = try XCTUnwrap(runner.lastApproval)
        let cards = c.$pendingApproval.compactMap { $0 }.sink { req in
            Task { @MainActor in
                c.resolve(.allow, requestID: req.id)
                c.end()
            }
        }
        defer { cards.cancel() }
        let allowed = await approve(Self.toolCall("readFile"))
        XCTAssertFalse(allowed)
        XCTAssertFalse(c.isActive)
    }

    func testVoiceStaleCardCannotApproveAnotherCall() async {
        let (c, _, _, _, _) = makeRunnable()
        defer { c.end() }
        c.autoApproveTools = false
        var previous: UUID?
        let cards = c.$pendingApproval.compactMap { $0 }.sink { req in
            Task { @MainActor in
                if let previous {
                    c.resolve(.allow, allowAll: true, requestID: previous)
                    XCTAssertEqual(c.pendingApproval?.id, req.id)
                }
                previous = req.id
                c.resolve(.deny, requestID: req.id)
            }
        }
        defer { cards.cancel() }
        for name in ["readFile", "writeFile"] {
            let allowed = await c.approvalDecision(for: Self.toolCall(name))
            XCTAssertFalse(allowed)
        }
        XCTAssertFalse(c.autoApproveTools)
    }

    func testAutoApproveReturnsTrueWithoutPrompting() async {
        let (c, _, _, _, _) = makeRunnable()
        c.autoApproveTools = true
        let allowed = await c.approvalDecision(for: Self.toolCall("shell"))
        XCTAssertTrue(allowed)
        XCTAssertNil(c.pendingApproval)                       // hands-free: no card shown
    }

    func testManualApprovalSuspendsThenAllows() async {
        let (c, _, _, _, _) = makeRunnable()
        c.autoApproveTools = false
        let decision = Task { await c.approvalDecision(for: Self.toolCall("writeFile")) }
        try? await Task.sleep(nanoseconds: 50_000_000)        // let the continuation register
        XCTAssertEqual(c.pendingApproval?.toolName, "writeFile")
        c.resolve(.allow)
        let allowed = await decision.value
        XCTAssertTrue(allowed)
        XCTAssertNil(c.pendingApproval)
    }

    func testManualApprovalDenyReturnsFalse() async {
        let (c, _, _, _, _) = makeRunnable()
        c.autoApproveTools = false
        let decision = Task { await c.approvalDecision(for: Self.toolCall("shell")) }
        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNotNil(c.pendingApproval)
        c.resolve(.deny)
        let allowed = await decision.value
        XCTAssertFalse(allowed)
        XCTAssertNil(c.pendingApproval)
    }

    func testAllowAllFlipsAutoApprove() async {
        let (c, _, _, _, _) = makeRunnable()
        c.autoApproveTools = false
        let decision = Task { await c.approvalDecision(for: Self.toolCall("shell")) }
        try? await Task.sleep(nanoseconds: 50_000_000)
        c.resolve(.allow, allowAll: true)
        let allowed = await decision.value
        XCTAssertTrue(allowed)
        XCTAssertTrue(c.autoApproveTools)                     // subsequent calls won't prompt
        // A follow-up call now auto-approves without a card.
        let next = await c.approvalDecision(for: Self.toolCall("editFile"))
        XCTAssertTrue(next)
        XCTAssertNil(c.pendingApproval)
    }

    func testEndDeniesPendingApproval() async {
        let (c, rec, _, _, _) = makeRunnable()
        c.autoApproveTools = false
        _ = await c.begin()
        rec.onFinalTranscript?("do a thing")
        let decision = Task { await c.approvalDecision(for: Self.toolCall("shell")) }
        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNotNil(c.pendingApproval)
        c.end()                                               // must not strand the continuation
        let allowed = await decision.value
        XCTAssertFalse(allowed)
        XCTAssertNil(c.pendingApproval)
        XCTAssertEqual(c.state, .idle)
    }

    // MARK: - Per-session binding (voice is ONE instance, bound to ONE chat)

    /// Voice is a single physical instance (one mic, one synthesizer); what is
    /// per-session is the BINDING — the conversation voice is in. The orb and
    /// the composer toggle's on-tint render only in the bound chat's tab, so
    /// enabling voice in agent 1's chat doesn't light up agent 2's or a new one.
    func testBeginBindsVoiceToItsLaunchSession() async {
        let (c, _, _, _, sid) = makeRunnable()
        XCTAssertNil(c.boundSessionId, "no binding before voice starts")
        _ = await c.begin()
        XCTAssertEqual(c.boundSessionId, sid, "begin binds to the turn context's session")
    }

    func testEndClearsTheBinding() async {
        let (c, _, _, _, _) = makeRunnable()
        _ = await c.begin()
        c.end()
        XCTAssertNil(c.boundSessionId, "an ended voice session owns no chat")
    }

    /// A spoken turn re-binds to wherever the turn actually routed — this is
    /// how a "hey mickey" handover moves the orb to mickey's thread (the turn
    /// context resolves the new agent's own session).
    func testSubmittedTurnRebindsToTheTurnsSession() async {
        let (c, rec, _, runner, _) = makeRunnable()
        _ = await c.begin()
        let moved = UUID()
        c.turnContext = { (moved, nil) }      // handover: context now resolves elsewhere
        rec.onFinalTranscript?("hello there")
        XCTAssertEqual(runner.calls.last?.sessionId, moved)
        XCTAssertEqual(c.boundSessionId, moved, "the binding follows the turn")
    }

    /// The pure decision the orb + toggle render from.
    func testVoiceOwnedHereScopesToTheBoundSession() {
        let bound = UUID(), other = UUID()
        XCTAssertTrue(VoiceModeController.voiceOwnedHere(isActive: true, boundSessionId: bound, sessionId: bound))
        XCTAssertFalse(VoiceModeController.voiceOwnedHere(isActive: true, boundSessionId: bound, sessionId: other),
                       "another chat's tab shows voice OFF")
        XCTAssertFalse(VoiceModeController.voiceOwnedHere(isActive: false, boundSessionId: bound, sessionId: bound),
                       "inactive voice is owned nowhere")
        XCTAssertTrue(VoiceModeController.voiceOwnedHere(isActive: true, boundSessionId: nil, sessionId: other),
                      "an active-but-unbound voice (defensive) shows everywhere rather than becoming invisible")
    }
}
