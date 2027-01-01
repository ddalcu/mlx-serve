import Foundation
import Combine

/// Drives one hands-free voice conversation: mic → transcript → submit the turn
/// to the shared `ChatTurnEngine` → observe the streamed answer via Combine →
/// speak it sentence-by-sentence → reopen the mic. Speech I/O is injected behind
/// protocols so the whole orchestration is unit-testable with fakes; the turn
/// runner is injected behind `TurnRunning` so tests can use a fake instead of a
/// live server.
///
/// The controller is **self-driving and window-independent**: once `bind(appState:)`
/// has wired it to the app, it submits turns and observes the active session with
/// no SwiftUI view in the loop. The in-window orb and the menu-bar tray panel are
/// just two views of the same controller.
@MainActor
final class VoiceModeController: ObservableObject {
    @Published private(set) var state: VoiceTurnState = .idle
    @Published private(set) var level: Float = 0
    @Published private(set) var isMuted = false
    /// True from a successful `begin()` until `end()`. The tray toggle binds to
    /// this; it stays true through a recoverable error so the panel can show it.
    @Published private(set) var isActive = false

    /// Set when enabling Voice hit a missing prerequisite (the mic, or the speech model). Drives a non-invasive
    /// notice + its fix in the voice panel; cleared on a clean start or on `end()`. nil = nothing to nag about.
    @Published private(set) var setupIssue: VoicePreflight.Issue?

    /// Hands-free agent runs: defaults ON for the tray voice assistant (it's
    /// hands-free by design). When OFF, each tool call surfaces a `pendingApproval`
    /// card in the panel/orb and the turn waits until the user allows or denies.
    @Published var autoApproveTools = true

    /// Voice-scoped Think / Agent / MCP toggles. Seeded from the chat session the
    /// user launches voice mode in (`ChatView.startVoiceMode`), then independent of
    /// the chat window's toolbar so talking and typing can run in different modes.
    @Published var agentMode = false
    @Published var enableThinking = false
    @Published var mcpMode = false

    /// Wake-word gate. When true (the default), the assistant ignores everything
    /// it hears until an utterance opens with the wake phrase ("Hey Loki"); the
    /// rest of that utterance becomes the query. A bare wake phrase arms the
    /// *next* utterance, so you can pause after "Hey Loki" and then speak the
    /// command. Persisted across launches.
    @Published var requireWakeWord: Bool {
        didSet {
            UserDefaults.standard.set(requireWakeWord, forKey: Self.wakeWordDefaultsKey)
            if !requireWakeWord { disarmFollowUp() }
        }
    }

    /// Set after a bare wake phrase ("Hey Loki" with no command); the next
    /// utterance is taken as the query without needing the wake word again.
    /// Surfaced as a "Go ahead…" hint in the tray/orb.
    @Published private(set) var awaitingWakeQuery = false

    /// The phrase to listen for. Follows Settings ▸ Voice ▸ Wake phrase live
    /// (subscribed in `bind(appState:)`, normalized, blank → default); a
    /// stored property so tests can set it directly.
    var wakePhrase: String = WakeWord.defaultPhrase

    /// Follows Settings ▸ Voice ▸ Thinking sound live; stops or resumes the cue immediately mid-turn.
    var thinkingSoundEnabled: Bool = true {
        didSet {
            if thinkingSoundEnabled != oldValue { updateLoadingTone() }
        }
    }

    /// Seconds of continued listening after the assistant answers (or after a
    /// bare wake phrase) during which a follow-up needs no wake word — roughly
    /// Google Assistant's "continued conversation" window (Alexa's follow-up
    /// mode is ~5 s). Each completed turn reopens it, so a back-and-forth flows
    /// without repeating "Hey Loki"; after it elapses in silence the wake word
    /// is required again. Tunable; a future settings field can expose it.
    var followUpWindow: TimeInterval = 8

    private let followUpTimer: FollowUpTimer
    private static let wakeWordDefaultsKey = "voiceModeRequireWakeWord"

    /// A tool call awaiting the user's decision (agent mode, auto-approve off).
    /// Surfaced in the tray panel and the in-window orb; resolved via `resolve(_:)`.
    @Published var pendingApproval: ToolApprovalRequest?
    // A chat can outlive its voice session and keep asking for tools after a restart.
    private var approvalTurn: UUID?

    /// Voices offered in the picker (best quality first) and the chosen one.
    @Published private(set) var availableVoices: [VoiceOption] = []
    @Published private(set) var selectedVoiceId: String?

    /// The shared generation engine. Wired by `bind(appState:)` in production;
    /// set directly with a fake in tests.
    var runner: (any TurnRunning)?
    /// Resolves the chat session a new turn runs against (creating one if needed)
    /// plus the app-level MCP flag and working directory for the turn config.
    /// Wired by `bind(appState:)`; set directly in tests.
    var turnContext: (() -> (sessionId: UUID, workingDirectory: String?))?

    /// The conversation voice is bound to. Voice is ONE physical instance (one
    /// mic, one wake listener, one synthesizer) — what is per-session is this
    /// BINDING: the orb and the composer toggle's on-tint render only in the
    /// bound chat's tab, spoken turns route here (not to whatever tab is
    /// active), the answer sink speaks only this session, and `bargeIn` stops
    /// only this session's turn. Set at `begin()` from the launch context
    /// (chat tab or the tray agent's own thread), re-bound by every submitted
    /// turn (a "hey mickey" handover moves it to mickey's thread), cleared at
    /// `end()`.
    @Published private(set) var boundSessionId: UUID?

    /// The pure decision the orb + toggle render from. nil bound while active
    /// is defensive (should not happen after begin) — show everywhere rather
    /// than making a live voice session invisible.
    nonisolated static func voiceOwnedHere(isActive: Bool,
                                           boundSessionId: UUID?,
                                           sessionId: UUID?) -> Bool {
        guard isActive else { return false }
        guard let boundSessionId else { return true }
        return boundSessionId == sessionId
    }
    /// The settings the next turn runs under: the active agent's overrides folded
    /// into the app defaults (`AgentResolution`). nil in tests → the voice-scoped
    /// toggles below are used verbatim, which is the pre-agents behavior.
    var resolveTurn: (() -> ResolvedAgentSettings)?
    /// Every agent's wake phrase, so hands-free listens for all of them at once.
    var agentPhrases: (() -> [(id: UUID, phrase: String)])?
    /// Make an agent active. Returns nil when the switch happened, or a sentence
    /// to SAY when it can't (its model isn't downloaded, a peer is offline).
    var selectAgent: ((UUID) -> String?)?
    /// The session's trailing speakable assistant message, consulted at turn
    /// submission (issue #119): whatever is already on the transcript when a
    /// turn is submitted is history the user has heard, never something to
    /// voice. Wired by `bind(appState:)`; nil in tests that drive
    /// `observeAssistant` directly.
    var alreadyHeardMessage: ((UUID) -> AnyHashable?)?

    private let recognizer: any SpeechRecognizing
    private let synthesizer: any SpeechSynthesizing
    private let loadingCue: any LoadingCue
    private let chime: WakeChime
    /// Whether the chat model hears the recording itself (`ModelInfo.speaks`): it gets the utterance's audio, and
    /// the chosen voice reads its answer like any other model's. Asked per turn.
    var modelSpeaks: (() -> Bool)?
    /// The chat window's tab folder index (mini RAG), as a typed turn there gets it.
    var turnDocumentIndex: ((UUID) -> DocumentIndex?)?
    /// The chat window's voice: every utterance is a turn (no wake word, no spoken agent switch), always in the
    /// session it was turned on in. The tray's voice is the other instance.
    let chatMode: Bool
    /// The chat window's voice has the microphone: the tray stays on but does not listen.
    private var micYielded = false
    private var chunker = SentenceChunker()
    private var streamComplete = false
    private var previewing = false
    private var resumeListeningAfterPreview = false
    private var cancellables = Set<AnyCancellable>()
    private var isBound = false
    private let voiceOptions: [VoiceOption]

    private static let voiceDefaultsKey = "voiceModeVoiceId"
    /// Which assistant message we're currently voicing — when it changes (e.g. a
    /// new message in an agent loop) we restart sentence chunking for it.
    private var speakingMessageId: AnyHashable?
    /// The assistant message that was already trailing the transcript when the
    /// current turn was submitted (issue #119: the ghost-replay bug). The engine
    /// flags the turn active BEFORE the user message lands in the session, so
    /// the Combine feed re-fires with the PREVIOUS turn's answer still trailing
    /// while we're `.thinking` — without this, that stale answer was adopted as
    /// a brand-new message and re-read in full before every reply.
    private var heardMessageId: AnyHashable?

    init(recognizer: any SpeechRecognizing,
         synthesizer: any SpeechSynthesizing,
         voices: [VoiceOption] = VoiceCatalog.systemVoices(),
         loadingCue: any LoadingCue = SystemLoadingCue(),
         followUpTimer: FollowUpTimer = RealFollowUpTimer(),
         chime: WakeChime = SystemWakeChime(),
         chatMode: Bool = false) {
        self.chatMode = chatMode
        self.recognizer = recognizer
        self.synthesizer = synthesizer
        self.loadingCue = loadingCue
        self.followUpTimer = followUpTimer
        self.chime = chime
        self.voiceOptions = voices
        // Default ON: the tray assistant is hands-free and listens continuously,
        // so without a wake word it would answer ambient conversation. Setting it
        // in the initializer doesn't trip `didSet`, so this costs no UserDefaults
        // write on launch.
        self.requireWakeWord = (UserDefaults.standard.object(forKey: Self.wakeWordDefaultsKey) as? Bool) ?? true
        wire()
        let initialLocale = SpeechLocale.reportingLocale(
            preferredLanguages: Locale.preferredLanguages, fallback: .current)
        setUpVoices(locale: initialLocale)
    }

    /// Production wiring: the system synthesizer is wrapped in the voice-clone
    /// router — when a clone clip is set in Settings, answers are spoken in the
    /// cloned voice via the server's TTS; otherwise (or on a failed synthesis)
    /// the wrapped system voice speaks. The controller only sees the protocol.
    convenience init(server: ServerManager, chatMode: Bool = false) {
        self.init(recognizer: makeSpeechRecognizer(),
                  synthesizer: ClonedVoiceSynthesizer(server: server), chatMode: chatMode)
    }

    func bindVoiceSettings(_ options: Published<ServerOptions>.Publisher) {
        options
            .map(\.voiceSilenceTimeout)
            .removeDuplicates()
            .sink { [weak self] in self?.recognizer.silenceTimeout = $0 }
            .store(in: &cancellables)

        options
            .map(\.thinkingSound)
            .removeDuplicates()
            .sink { [weak self] in self?.thinkingSoundEnabled = $0 }
            .store(in: &cancellables)
    }

    /// Wire the controller to the app: use its `ChatTurnEngine` as the runner and
    /// subscribe to the active session so streamed answers are spoken with no
    /// window open. Idempotent — safe to call once from `AppState`.
    func bind(appState: AppState) {
        guard !isBound else { return }
        isBound = true
        runner = appState.chatEngine
        modelSpeaks = { [weak appState] in appState?.server.chatModelInfo?.speaks == true }
        turnContext = { [weak appState, weak self] in
            guard let appState else { return (UUID(), nil) }
            // Route by AGENT, not by whatever tab is open: each agent keeps its
            // own conversation, so a spoken handover continues that agent's
            // thread (creating it on first use) rather than talking into — or
            // rebranding — someone else's. With no agent picked, the BOUND
            // session (where voice was enabled) — never the active tab: peeking
            // at another chat mid-voice must not move the conversation there.
            let sid: UUID
            if let self, self.chatMode, let bound = self.boundSessionId {
                sid = bound
            } else if appState.defaultAgentId == nil,
               let bound = self?.boundSessionId,
               appState.chatSessions.contains(where: { $0.id == bound }) {
                sid = bound
            } else {
                sid = appState.sessionForAgent(appState.defaultAgentId)
            }
            let wd = appState.chatSessions.first { $0.id == sid }?.workingDirectory
            return (sid, wd)
        }
        // Agents: which one is answering, everyone who is listening, and what a
        // spoken switch does. The voice-scoped toggles remain the DEFAULTS the
        // active agent overrides — with no agent picked, nothing changes.
        resolveTurn = { [weak appState, weak self] in
            guard let appState, let self else { return ResolvedAgentSettings() }
            // The voice CONVERSATION's session decides (its agent pick wins) —
            // the active tab is only the fallback before a binding exists.
            let sid = self.boundSessionId ?? appState.activeChatId
            let session = appState.chatSessions.first { $0.id == sid }
            // A chat tab's own pick wins for that conversation; otherwise the
            // tray's agent answers.
            let agentId = session?.agentId ?? (self.chatMode ? nil : appState.defaultAgentId)
            // The chat window's voice runs under the tab's own toggles, read now: switching Tools on mid-voice counts.
            let tab = self.chatMode ? session.map(Self.chatToggles) : nil
            return appState.resolvedAgentSettings(
                agentId: agentId,
                toolsEnabled: tab?.tools ?? self.agentMode,
                mcpEnabled: tab?.mcp ?? self.mcpMode,
                thinkingEnabled: tab?.thinking ?? self.enableThinking,
                autoApprove: self.autoApproveTools,
                workingDirectory: session?.workingDirectory,
                disabledTools: tab?.disabled ?? [],
                reasoningEffort: tab?.effort ?? .low)
        }
        turnDocumentIndex = chatMode ? { [weak appState] sid in appState?.documentIndexes[sid] } : nil
        agentPhrases = { [weak appState] in
            guard let appState else { return [] }
            return appState.agents.wakePhrases
        }
        alreadyHeardMessage = { [weak appState] sid in
            guard let appState,
                  let session = appState.chatSessions.first(where: { $0.id == sid }) else { return nil }
            return Self.messageToVoice(in: session.messages)?.id
        }
        selectAgent = { [weak appState, weak self] id in
            guard let appState, let agent = appState.agents.agent(id: id) else { return nil }
            let decision = appState.agentModelDecision(for: agent)
            if let decline = AgentModelSwitch.spokenDecline(agentName: agent.name, decision: decision) {
                return decline
            }
            // Switch WHO is answering; the turn then routes itself into that
            // agent's own thread (`turnContext`). Deliberately no `setAgent` on
            // the current session — a handover moves the conversation, it doesn't
            // rebrand the one you were already having. The voice BINDING moves
            // with it immediately (not at the next turn) so the orb is already
            // in the new agent's tab when it introduces itself.
            appState.defaultAgentId = id
            self?.boundSessionId = appState.sessionForAgent(id)
            return nil
        }

        // Wake phrase, applied live: the ACTIVE agent's own phrase when it has
        // one, else Settings ▸ Voice. Both are normalized ("Hey, Jarvis!" →
        // "hey jarvis"), and a blank field falls back rather than producing a
        // never-matching gate (`WakeWord.activePhrase`).
        //
        // It tracks `defaultAgentId` because that is what every route to "who is
        // answering" already sets — the tray's pick, a spoken handover
        // (`selectAgent`), and opening voice from a chat tab, which adopts that
        // tab's agent. Without the agent half, voice launched from a chat with
        // its own wake phrase kept listening for the global one while the agent
        // introduced itself by name.
        Publishers.CombineLatest(appState.$serverOptions, appState.$defaultAgentId)
            .map { [weak appState] options, agentId in
                WakeWord.activePhrase(agentPhrase: appState?.agents.agent(id: agentId)?.wakePhrase,
                                      global: options.wakePhrase)
            }
            .removeDuplicates()
            .sink { [weak self] in self?.wakePhrase = $0 }
            .store(in: &cancellables)

        bindVoiceSettings(appState.$serverOptions)

        // Feed the active session's trailing assistant message into the
        // synthesizer whenever the conversation changes OR generation flips.
        // Replaces the chat view's `onChange(voiceFeedKey)` / `onChange(isGenerating)`
        // and, crucially, works with no chat window open. `observeAssistant`
        // itself no-ops unless we're mid-turn (thinking/speaking), so this is a
        // cheap pass-through when voice is idle or a plain text turn is running.
        // `generating` is scoped to the VOICE session, not the whole engine:
        // with the multi-turn engine a background tab's turn would otherwise
        // hold `generating` true after the spoken answer finished, and the
        // final sentence would never flush to the synthesizer. The session is
        // the BOUND one, not the active tab — viewing tab B while voice runs
        // in tab A must not make voice read B's (possibly streaming, typed)
        // answer aloud.
        Publishers.CombineLatest(appState.$chatSessions, appState.chatEngine.$activeTurnSessionIds)
            .sink { [weak self, weak appState] sessions, activeTurns in
                guard let self, let appState else { return }
                let sid = self.boundSessionId ?? appState.activeChatId
                guard let session = sessions.first(where: { $0.id == sid }),
                      let last = Self.messageToVoice(in: session.messages) else { return }
                self.observeAssistant(messageId: last.id, content: last.content,
                                      generating: activeTurns.contains(session.id))
            }
            .store(in: &cancellables)

        // Auto-shutdown: when the server leaves the running state (user hit
        // Stop in the tray, a model switch is restarting it, or it crashed),
        // close voice mode so the toggle can't sit "on" over a dead server.
        // `removeDuplicates` collapses the unrelated status churn (.starting →
        // .running, /props ticks) to just the running-flag flips, and the
        // method itself no-ops unless voice is active, so the immediate replay
        // of the current status on subscribe costs nothing.
        appState.server.$status
            .map { $0 == .running }
            .removeDuplicates()
            .sink { [weak self] running in self?.serverStatusChanged(serverRunning: running) }
            .store(in: &cancellables)
    }

    /// Build the picker list and choose the active voice: a persisted choice if it
    /// still exists, otherwise the highest-quality voice for the user's language
    /// (so we don't default to the robotic compact voice).
    private func setUpVoices(locale: Locale) {
        let prefix = locale.language.languageCode?.identifier ?? "en"
        availableVoices = VoiceCatalog.options(from: voiceOptions, preferredLanguagePrefix: prefix)
        let saved = UserDefaults.standard.string(forKey: Self.voiceDefaultsKey)
        let chosen = (saved != nil && availableVoices.contains { $0.id == saved }) ? saved
            : VoiceCatalog.defaultVoiceId(from: voiceOptions, preferredLanguagePrefix: prefix)
        selectedVoiceId = chosen
        synthesizer.voiceIdentifier = chosen
    }

    /// Pick a voice: applies immediately, persists, and (when idle/listening)
    /// speaks a short sample so the change is audible.
    func selectVoice(_ id: String?) {
        selectedVoiceId = id
        synthesizer.voiceIdentifier = id
        UserDefaults.standard.set(id, forKey: Self.voiceDefaultsKey)
        if state == .listening || state == .idle { previewVoice() }
    }

    /// Speak a short sample in the current voice without disturbing the turn
    /// machine; pauses the mic so the sample isn't transcribed back in.
    func previewVoice() {
        guard state == .listening || state == .idle else { return }
        resumeListeningAfterPreview = (state == .listening) && !isMuted
        recognizer.stop()
        previewing = true
        synthesizer.enqueue("Hi, this is how I'll sound.")
    }

    private func wire() {
        // The chat window's turn is the recording itself when the model hears it: no transcript needed. The tray's
        // wake word always needs words.
        recognizer.wantsWords = { [weak self] in
            guard let self, self.chatMode else { return true }
            return self.modelSpeaks?() != true
        }
        recognizer.onSpeechStarted = { [weak self] in self?.handleSpeechStarted() }
        recognizer.onFinalTranscript = { [weak self] t in self?.handleFinalTranscript(t) }
        recognizer.onUnrecognizedSpeech = { [weak self] in self?.handleUnrecognizedSpeech() }
        recognizer.onError = { [weak self] m in self?.send(.failed(m)) }
        synthesizer.onQueueDrained = { [weak self] in self?.handleQueueDrained() }
    }

    // MARK: Public lifecycle

    /// Authorize, open the mic and enter the listening state. Returns false if the pre-flight
    /// fails; a mic that then cannot open is reported through the recognizer's `onError`.
    /// `session`: the conversation to talk into (the chat window's tab); nil routes like the tray.
    func begin(session: UUID? = nil) async -> Bool {
        // Non-invasive pre-flight: the mic and the speech model; if one is missing, surface a precise notice in the
        // panel instead of opening a dead mic. No modal.
        let snapshot = await recognizer.preflight()
        if let issue = VoicePreflight.firstIssue(snapshot) {
            setupIssue = issue
            send(.failed(VoicePreflight.shortMessage(for: issue)))
            return false
        }
        setupIssue = nil
        send(.start)
        isActive = true
        // Bind to the conversation voice will talk into — the launching chat
        // tab, or the tray agent's own thread. The orb/toggle render only in
        // this session's tab from here on.
        boundSessionId = session ?? turnContext?().sessionId
        // Fire-and-forget: pre-embed a clone reference clip NOW so the first
        // spoken sentence starts from a warm speaker-embedding cache
        // (docs/qwentts-cache.md — the only lever for the first sentence).
        synthesizer.prewarm()
        disarmFollowUp()              // a fresh session always starts behind the wake word
        startListening()
        return state == .listening
    }

    /// The mic heard sound but the speech model found no words (a cough, a door): keep listening.
    private func handleUnrecognizedSpeech() {
        guard isActive, state == .recognizing else { return }
        send(.utteranceDismissed)
    }

    /// Close voice mode and release all audio resources.
    func end() {
        // Don't strand a suspended approval continuation — deny it so the agent
        // loop can unwind cleanly instead of hanging on an awaited continuation.
        invalidateApproval()
        send(.stop)
        recognizer.stop()
        synthesizer.shutdown()   // stop + release the clone TTS model, if loaded
        resetTurn()
        level = 0
        isMuted = false
        isActive = false
        boundSessionId = nil
        setupIssue = nil
        disarmFollowUp()
    }

    /// React to the server's run state. The hands-free assistant is useless
    /// without a running server to generate answers, so when the server leaves
    /// the running state — the user hit Stop, a model switch is restarting it,
    /// or it crashed — we close voice mode. Otherwise the tray toggle keeps
    /// showing "on" against a dead server with the mic still hot, listening into
    /// a void. No-op when voice isn't active or the server is up.
    func serverStatusChanged(serverRunning: Bool) {
        guard !serverRunning, isActive else { return }
        end()
    }

    /// Whether there's an in-flight answer to cut off — the assistant is
    /// generating or speaking (or the user is mid-utterance). Mirrors `bargeIn`'s
    /// guard so the tray "Stop" control is enabled exactly when pressing it does
    /// something.
    var canInterrupt: Bool {
        state == .speaking || state == .thinking || state == .recognizing
    }

    /// Cut the assistant off and listen again — the tray "Stop" control, an orb
    /// tap, or a detected talk-over. Unlike a TTS-only interrupt this also stops
    /// the underlying turn runner, so a long stream or an agent loop can't keep
    /// producing more text to speak after you've decided to move on. The chat
    /// session is left intact (use "New" to also clear context).
    func bargeIn() {
        guard canInterrupt else { return }
        // Flip to listening *first*: the runner's stop synchronously publishes
        // the turn-state change, which re-enters our Combine sink. With the
        // state already `.listening`, `observeAssistant` no-ops there instead of
        // flushing one last sentence into a synthesizer we're about to silence.
        send(.bargeIn)
        invalidateApproval()
        // Scoped to the VOICE conversation's turn: with the multi-turn engine,
        // a global stop() here would also kill unrelated chat tabs mid-stream.
        if let sid = boundSessionId {
            runner?.stop(sessionId: sid)
        } else {
            runner?.stop()
        }
        synthesizer.stop()
        resetTurn()
        // Release the mic before reopening it. When barge-in fires from
        // `.recognizing` (the user made a noise that tripped VAD but never
        // finalized — e.g. just tapping Stop), the recognizer is *still live*:
        // `handleFinalTranscript`'s `recognizer.stop()` never ran. Calling
        // `startListening()` → `recognizer.start()` on the running AVAudioEngine
        // re-installs the input tap, which floods/wedges the main thread and
        // freezes the tray ("buttons dead, dropdown still works"). Stopping first
        // gives a clean stop→start cycle; it's a harmless no-op when the mic was
        // already off (barge-in from `.speaking`/`.thinking`).
        recognizer.stop()
        startListening()
    }

    /// Stop/resume capturing without leaving voice mode.
    /// The chat window's voice took (true) or released (false) the microphone. The tray stays on and keeps its
    /// state; it only stops listening meanwhile, so it neither hears nor answers what is said to the chat.
    func yieldMicrophone(_ yielded: Bool) {
        guard yielded != micYielded else { return }
        micYielded = yielded
        if yielded {
            recognizer.stop()
            if state == .recognizing { send(.utteranceDismissed) }
        } else if isActive, state == .listening {
            startListening()
        }
    }

    func toggleMute() {
        isMuted.toggle()
        if isMuted { recognizer.stop() }
        else if state == .listening { startListening() }
    }

    // MARK: Turn submission + approval

    /// A chat tab's Think / Tools / MCP / reasoning effort and per-chat tool switches, as its composer keeps them.
    nonisolated static func chatToggles(_ s: ChatSession)
        -> (tools: Bool, mcp: Bool, thinking: Bool, disabled: Set<AgentToolKind>, effort: ReasoningEffort) {
        (s.mode == .agent, s.useMCP, s.enableThinking, ChatSession.disabledToolKinds(s.disabledTools), s.reasoningEffort)
    }

    /// Submit the finalized user transcript to the shared engine. Always uses a
    /// `voiceStyle` config so spoken answers stay short and Markdown-free; agent
    /// Agent, thinking, and MCP all come from the voice-scoped toggles.
    private func submitTurn(_ text: String, pcm: [Float] = []) {
        guard let runner, let ctx = turnContext?() else { return }
        invalidateApproval()
        boundSessionId = ctx.sessionId
        // Mark the transcript's current trailing answer as heard BEFORE the
        // engine publishes anything: the stale republish at turn start (turn
        // active, user message not yet appended) must not re-voice it.
        if let heard = alreadyHeardMessage?(ctx.sessionId) { heardMessageId = heard }
        // One builder, like every other turn site: the active agent's persona,
        // tools, sampling and workspace, with the voice-scoped toggles as the
        // defaults it overrides.
        let resolved = resolveTurn?() ?? ResolvedAgentSettings(
            agentId: nil,
            tools: Set(AgentToolKind.allCases),
            toolsEnabled: agentMode,
            mcpEnabled: mcpMode,
            thinkingEnabled: enableThinking,
            workingDirectory: ctx.workingDirectory)
        var config = ChatTurnEngine.TurnConfig.from(resolved, voiceStyle: true, documentIndex: turnDocumentIndex?(ctx.sessionId))
        // The engine's auto-approve path skips the closure entirely. Even a
        // hands-free turn must still belong to the active voice session.
        config.autoApprove = false
        // A model that hears gets the utterance itself (tone and all), tools or not; its text answer is read below.
        var audio: [ChatAudio]? = nil
        var userText = text
        if modelSpeaks?() == true, !pcm.isEmpty {
            audio = [ChatAudio(name: "voice.wav", pcm: pcm.withUnsafeBufferPointer { Data(buffer: $0) })]
            userText = ""
        }
        // Words were skipped for a model that heard, and it no longer does: nothing to send.
        guard audio != nil || !userText.isEmpty else { send(.turnFinished); startListening(); return }
        let turn = UUID()
        approvalTurn = turn
        runner.runTurn(sessionId: ctx.sessionId, userText: userText, images: nil, videos: nil, audio: audio,
                       config: config, approval: { [weak self, ask = resolved.asksEveryTime, auto = resolved.autoApprove] tc in
            guard !Task.isCancelled, let self, self.isActive, self.approvalTurn == turn,
                  self.boundSessionId == ctx.sessionId else { return false }
            if auto && !ask { return true }
            let allowed = await self.approvalDecision(for: tc, askEveryTime: ask)
            return allowed && self.approvalTurn == turn && self.boundSessionId == ctx.sessionId
        })
    }

    private func invalidateApproval() {
        approvalTurn = nil
        resolve(.deny)
    }

    /// An agent's explicit prompt requirement wins over any earlier hands-free choice.
    func approvalDecision(for tc: APIClient.ToolCall, askEveryTime: Bool = false) async -> Bool {
        guard !Task.isCancelled else { return false }
        if !askEveryTime && autoApproveTools { return true }
        guard pendingApproval == nil else { return false }
        let id = UUID()
        let choice: ToolApprovalChoice = await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                pendingApproval = ToolApprovalRequest(
                    id: id, allowsAlways: !askEveryTime, toolName: tc.name,
                    arguments: tc.arguments, rawArguments: tc.rawArguments, continuation: cont)
            }
        } onCancel: {
            Task { @MainActor [weak self] in
                self?.resolve(.deny, requestID: id)
            }
        }
        return choice == .allow && !Task.isCancelled
    }

    /// Resume a pending approval with the user's choice. `allowAll` flips
    /// `autoApproveTools` so the rest of the hands-free turn doesn't block again.
    func resolve(_ choice: ToolApprovalChoice, allowAll: Bool = false, requestID: UUID? = nil) {
        guard let req = pendingApproval, requestID == nil || requestID == req.id else { return }
        if allowAll && req.allowsAlways && choice == .allow { autoApproveTools = true }
        req.continuation.resume(returning: choice)
        pendingApproval = nil
    }

    /// Fed via Combine whenever the active assistant message changes. `content`
    /// is the visible answer only — reasoning lives in a separate field upstream
    /// and never reaches here, so the thinking trace is never spoken. The turn
    /// ends when `generating` goes false (covers multi-message agent loops, not
    /// just a single message's streaming flag).
    func observeAssistant(messageId: AnyHashable?, content: String, generating: Bool) {
        guard state == .thinking || state == .speaking else { return }
        // A message that was already on the transcript when this turn was
        // submitted is history — never re-voice it (issue #119's ghost replay).
        if let messageId, messageId == heardMessageId { return }

        if messageId != speakingMessageId {
            // Switching messages (e.g. agent loop): speak the previous message's
            // buffered tail before chunking the new one from scratch.
            if speakingMessageId != nil {
                for sentence in chunker.flush() { synthesizer.enqueue(sentence) }
            }
            speakingMessageId = messageId
            chunker = SentenceChunker()
        }
        if !content.isEmpty, state == .thinking { send(.responseStarted) }

        let clean = SpeechSanitizer.spokenText(from: content)
        for sentence in chunker.ingest(fullText: clean) { synthesizer.enqueue(sentence) }

        if !generating {
            for sentence in chunker.flush() { synthesizer.enqueue(sentence) }
            streamComplete = true
            maybeFinishTurn()
        }
        level = recognizer.level
        updateLoadingTone()   // speaking now → silence the cue
    }

    // MARK: Recognizer events

    private func handleSpeechStarted() {
        // The user is responding inside the follow-up window — freeze the disarm
        // timer so it can't expire mid-sentence and drop the finalized utterance.
        if awaitingWakeQuery { followUpTimer.cancel() }
        if state == .listening { send(.speechStarted) }
    }

    private func handleFinalTranscript(_ text: String) {
        guard state == .listening || state == .recognizing else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // No words is a turn only where none were asked for (the chat window, a model that hears the recording).
        guard !trimmed.isEmpty || (chatMode && !recognizer.utterancePCM.isEmpty) else { return }

        guard let query = wakeWordGate(trimmed) else {
            // Ambient speech we weren't addressed in, or a bare wake phrase that
            // only arms the next utterance → drop it and keep listening. The
            // recognizer already recycled itself for the next utterance.
            send(.utteranceDismissed)
            return
        }

        disarmFollowUp()                  // entering a turn closes any open follow-up window
        recognizer.stop()                 // mic off while the model thinks/speaks
        resetTurn()
        send(.transcriptFinalized)
        submitTurn(query, pcm: recognizer.utterancePCM)
    }

    /// Decide what (if anything) to submit for a finalized utterance under the
    /// wake-word policy. Returns the query to send, or nil when the utterance
    /// should be ignored — either no wake word was present, or it was a bare wake
    /// phrase that only arms the next utterance. Mutates `awaitingWakeQuery`.
    func wakeWordGate(_ utterance: String) -> String? {
        if chatMode { return utterance }
        // An agent's own name always addresses THAT agent — checked first, and
        // even in always-on mode, because "hey chef" is a request to hand the
        // conversation over, not a question for whoever is active.
        if let phrases = agentPhrases?(), !phrases.isEmpty,
           let hit = WakeWord.match(utterance, phrases: phrases) {
            // A switch that can't happen is declined OUT LOUD; answering as the
            // previous agent is the failure the user can't see.
            if let decline = selectAgent?(hit.id) {
                synthesizer.enqueue(decline)
                return nil
            }
            chime.play()
            if hit.query.isEmpty { armFollowUp(); return nil }
            return hit.query
        }
        guard requireWakeWord else { return utterance }     // always-on mode
        if awaitingWakeQuery {                              // bare wake phrase last time
            awaitingWakeQuery = false
            return utterance
        }
        guard let remainder = WakeWord.strip(utterance, phrase: wakePhrase) else {
            return nil                                      // not addressed to the assistant
        }
        chime.play()                                        // heard "Hey Loki" → audible acknowledgement
        if remainder.isEmpty {                             // bare "Hey Loki" → open the window
            armFollowUp()
            return nil
        }
        return remainder
    }

    /// Whether a session message should be read aloud. We voice only genuine
    /// assistant answers — never the agent loop's tool-call / result summary
    /// cards (`isAgentSummary`), which would otherwise be spoken verbatim as
    /// "shell command date" / "shell, arrow, Thu Jun 4…".
    nonisolated static func isSpeakable(_ message: ChatMessage) -> Bool {
        message.role == .assistant && !message.isAgentSummary
    }

    /// The message (if any) the synthesizer should be tracking right now: only
    /// the *very last* message in the session, and only if it's speakable.
    ///
    /// Crucially we do NOT scan backward for the last speakable message — at the
    /// start of a new turn the last entry is the user's question (or a tool
    /// summary mid-loop), and reaching back would re-voice the *previous* turn's
    /// answer (the "it repeats the time before answering" bug). Returning nil
    /// there is correct: there's nothing new to speak until the assistant's
    /// reply lands as the last message.
    nonisolated static func messageToVoice(in messages: [ChatMessage]) -> ChatMessage? {
        guard let last = messages.last, isSpeakable(last) else { return nil }
        return last
    }

    // MARK: Follow-up window

    /// Open the follow-up window: accept the next utterance as a query with no
    /// wake word, but only for `followUpWindow` seconds of silence, after which
    /// the wake word is required again. No-op when the wake word is disabled
    /// (always-on already accepts everything).
    private func armFollowUp() {
        guard requireWakeWord else { return }
        awaitingWakeQuery = true
        followUpTimer.schedule(after: followUpWindow) { [weak self] in
            self?.followUpExpired()
        }
    }

    /// Close the follow-up window immediately and cancel its timer.
    private func disarmFollowUp() {
        awaitingWakeQuery = false
        followUpTimer.cancel()
    }

    /// The follow-up window elapsed with no speech → require the wake word again.
    /// Internal (not private) so the timer wiring is unit-testable.
    func followUpExpired() {
        awaitingWakeQuery = false
    }

    // MARK: Synthesizer events

    private func handleQueueDrained() {
        if previewing {
            previewing = false
            if resumeListeningAfterPreview { startListening() }
            updateLoadingTone()
            return
        }
        if streamComplete { finishTurn() }   // → listening (send updates the cue)
        else { updateLoadingTone() }         // tool-wait gap: still generating → cue resumes
    }

    private func maybeFinishTurn() {
        // Nothing queued (e.g. an empty answer) → finish now; otherwise the drain
        // callback closes the turn once the last utterance finishes.
        if streamComplete && !synthesizer.isSpeaking { finishTurn() }
    }

    private func finishTurn() {
        guard state == .speaking || state == .thinking else { return }
        resetTurn()
        send(.turnFinished)
        startListening()
        if !chatMode { armFollowUp() }   // continued conversation: next utterance needs no wake word
    }

    // MARK: Presentation

    /// Listening-state prompt under the current wake-word policy. Each surface
    /// phrases the muted case its own way, so this covers only the unmuted
    /// states: "Go ahead…" once a bare wake phrase armed the next utterance,
    /// "Say "Hey Loki"…" while waiting for the wake word, plain "Listening…" when
    /// the wake word is off.
    var listeningPrompt: String {
        if chatMode { return "Listening…" }
        if awaitingWakeQuery { return "Go ahead…" }
        if requireWakeWord { return "Say “\(wakePhraseDisplay)”…" }
        return "Listening…"
    }

    /// The wake phrase title-cased for display ("hey loki" → "Hey Loki").
    var wakePhraseDisplay: String { WakeWord.display(wakePhrase) }

    // MARK: Helpers


    private func resetTurn() {
        streamComplete = false
        speakingMessageId = nil
        chunker = SentenceChunker()
    }

    private func startListening() {
        guard !isMuted, !micYielded else { return }
        recognizer.start()
    }

    /// Whether the reply in flight for this chat is one voice mode speaks.
    func willRead(_ sessionId: UUID) -> Bool {
        (state == .thinking || state == .speaking) && boundSessionId == sessionId
    }

    private func send(_ event: VoiceTurnEvent) {
        state = VoiceTurnMachine.reduce(state, on: event)
        updateLoadingTone()
    }

    /// Play the loading cue while the model is busy but nothing is being spoken:
    /// generating the first tokens (thinking), or a mid-answer gap waiting on more
    /// content / a tool call. Silent while the synthesizer is actually speaking,
    /// while listening, and when idle.
    private func updateLoadingTone() {
        let busy = thinkingSoundEnabled && (state == .thinking || (state == .speaking && !synthesizer.isSpeaking))
        if busy { loadingCue.start() } else { loadingCue.stop() }
    }
}
