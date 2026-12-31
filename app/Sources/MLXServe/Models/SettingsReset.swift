import Foundation

/// One field a section's "Reset" restores.
///
/// The `name` is the `ServerOptions` stored-property label; `apply` is what
/// actually runs. They're checked against each other by
/// `SettingsSectionResetTests` — the name feeds a reflection guard proving the
/// section→fields map covers every field exactly once, and a second test proves
/// the closure really resets the field its name claims.
struct SettingsFieldReset {
    let name: String
    let apply: (inout ServerOptions, ServerOptions) -> Void
}

/// Scoped "Reset to Defaults" for the Settings screen.
///
/// Before the sidebar there was one global button. With a sidebar, that button
/// sits at the bottom of whatever single section you're viewing, where "Reset to
/// Defaults" unavoidably reads as "reset THIS section" — so it now does exactly
/// that, and the confirmation says which scope it's about to apply
/// (`confirmMessage`). "All Settings" keeps the original whole-screen behavior.
///
/// The map below must stay COMPLETE: a field no section claims could never be
/// reset from the UI again, and one claimed twice would be clobbered from the
/// wrong pane. That's enforced by reflection, not by review.
enum SettingsReset {

    /// Fields restored when `category`'s Reset button is pressed. Empty for
    /// sections with nothing of their own to reset.
    static func fields(for category: SettingsCategory) -> [SettingsFieldReset] {
        switch category {
        // Updates holds no settings, and About is links only. None offers a section Reset button (`isResettable`), rather
        // than a button that does nothing. Interface is the same shape:
        // `@AppStorage`-backed display prefs, not a `ServerOptions` field —
        // each of its rows (appearance/accent/text size/compact/shortcut)
        // carries its own control default or Reset (the shortcut row's).
        // Providers live in providers.json, edited row by row in their own pane.
        case .updates, .about, .interface, .providers, .backup:
            return []

        // The model folder rows inside Server live in `ModelRoots` (UserDefaults), not in
        // ServerOptions: each carries its own Clear/Reset, so Server's Reset never touches them.
        case .server:
            return [
                f("host") { $0.host = $1.host },
                f("port") { $0.port = $1.port },
                f("ctxSize") { $0.ctxSize = $1.ctxSize },
                f("noVision") { $0.noVision = $1.noVision },
                f("logLevel") { $0.logLevel = $1.logLevel },
                f("logToFile") { $0.logToFile = $1.logToFile },
                // No UI row of its own (CLI-only), but it IS a server flag —
                // some section has to own it or it can never be restored.
                f("requestTimeout") { $0.requestTimeout = $1.requestTimeout },
                f("enableMetrics") { $0.enableMetrics = $1.enableMetrics },
                f("apiKey") { $0.apiKey = $1.apiKey },
                f("apiKeyStrict") { $0.apiKeyStrict = $1.apiKeyStrict },
                f("allowOrigins") { $0.allowOrigins = $1.allowOrigins },
                f("toolAutocorrect") { $0.toolAutocorrect = $1.toolAutocorrect },
                f("quitKeepsRunning") { $0.quitKeepsRunning = $1.quitKeepsRunning },
                f("restartOnCrash") { $0.restartOnCrash = $1.restartOnCrash },
            ]

        case .lanSharing:
            return [
                f("lanShareEnabled") { $0.lanShareEnabled = $1.lanShareEnabled },
                f("lanShareAll") { $0.lanShareAll = $1.lanShareAll },
                f("lanSharedModels") { $0.lanSharedModels = $1.lanSharedModels },
                f("lanDiscoverEnabled") { $0.lanDiscoverEnabled = $1.lanDiscoverEnabled },
                f("lanName") { $0.lanName = $1.lanName },
                f("clusterRole") { $0.clusterRole = $1.clusterRole },
                f("clusterMode") { $0.clusterMode = $1.clusterMode },
                f("clusterModelPath") { $0.clusterModelPath = $1.clusterModelPath },
                f("clusterDevice") { $0.clusterDevice = $1.clusterDevice },
                f("clusterCoordinator") { $0.clusterCoordinator = $1.clusterCoordinator },
            ]

        case .specDecode:
            return [
                f("enablePLD") { $0.enablePLD = $1.enablePLD },
                f("pldDraftLen") { $0.pldDraftLen = $1.pldDraftLen },
                f("pldKeyLen") { $0.pldKeyLen = $1.pldKeyLen },
                f("enableMTP") { $0.enableMTP = $1.enableMTP },
                f("mtpDepth") { $0.mtpDepth = $1.mtpDepth },
                f("enableDSpark") { $0.enableDSpark = $1.enableDSpark },
                f("enableRecall") { $0.enableRecall = $1.enableRecall },
                f("recallGiB") { $0.recallGiB = $1.recallGiB },
                f("recallShared") { $0.recallShared = $1.recallShared },
            ]

        case .memory:
            return [
                f("skipMemPreflight") { $0.skipMemPreflight = $1.skipMemPreflight },
                f("osReserveGiB") { $0.osReserveGiB = $1.osReserveGiB },
                f("maxResidentMemGB") { $0.maxResidentMemGB = $1.maxResidentMemGB },
                f("maxResidentModels") { $0.maxResidentModels = $1.maxResidentModels },
                f("idleEvictSecs") { $0.idleEvictSecs = $1.idleEvictSecs },
                f("kvQuant") { $0.kvQuant = $1.kvQuant },
                f("hotPrefixCacheEnabled") { $0.hotPrefixCacheEnabled = $1.hotPrefixCacheEnabled },
                f("prefixCacheEntries") { $0.prefixCacheEntries = $1.prefixCacheEntries },
                f("prefixCacheMem") { $0.prefixCacheMem = $1.prefixCacheMem },
                f("pleGather") { $0.pleGather = $1.pleGather },
            ]

        // One section, so one reset: the universal knob and the MLX-only ones.
        case .performance:
            return [
                f("tokenizeCacheEntries") { $0.tokenizeCacheEntries = $1.tokenizeCacheEntries },
                f("prefillChunk") { $0.prefillChunk = $1.prefillChunk },
                f("maxConcurrent") { $0.maxConcurrent = $1.maxConcurrent },
                f("batchedDecode") { $0.batchedDecode = $1.batchedDecode },
                f("decodeAttnQuantChoice") { $0.decodeAttnQuantChoice = $1.decodeAttnQuantChoice },
                f("enablePrefixCacheDisk") { $0.enablePrefixCacheDisk = $1.enablePrefixCacheDisk },
                f("prefixCacheDisk") { $0.prefixCacheDisk = $1.prefixCacheDisk },
                f("enablePrefixCacheValkey") { $0.enablePrefixCacheValkey = $1.enablePrefixCacheValkey },
                f("prefixCacheValkey") { $0.prefixCacheValkey = $1.prefixCacheValkey },
                f("prefixCacheValkeyNamespace") { $0.prefixCacheValkeyNamespace = $1.prefixCacheValkeyNamespace },
            ]

        case .neuralEngine:
            return [
                f("anePrefill") { $0.anePrefill = $1.anePrefill },
                f("aneImage") { $0.aneImage = $1.aneImage },
                f("aneVideo") { $0.aneVideo = $1.aneVideo },
                f("aneAudio") { $0.aneAudio = $1.aneAudio },
                f("w8a8") { $0.w8a8 = $1.w8a8 },
                f("aneSlots") { $0.aneSlots = $1.aneSlots },
            ]

        case .engines:
            return [
                f("enableSplash") { $0.enableSplash = $1.enableSplash },
                f("mlxGguf") { $0.mlxGguf = $1.mlxGguf },
                f("llamaKvQuant") { $0.llamaKvQuant = $1.llamaKvQuant },
                f("llamaCacheEntries") { $0.llamaCacheEntries = $1.llamaCacheEntries },
                f("llamaMtpDrafts") { $0.llamaMtpDrafts = $1.llamaMtpDrafts },
                f("llamaUbatch") { $0.llamaUbatch = $1.llamaUbatch },
            ]

        case .requestDefaults:
            return [
                f("defaultMaxTokens") { $0.defaultMaxTokens = $1.defaultMaxTokens },
                f("defaultTemperature") { $0.defaultTemperature = $1.defaultTemperature },
                f("defaultTopP") { $0.defaultTopP = $1.defaultTopP },
                f("defaultTopK") { $0.defaultTopK = $1.defaultTopK },
                f("defaultRepeatPenalty") { $0.defaultRepeatPenalty = $1.defaultRepeatPenalty },
                f("defaultPresencePenalty") { $0.defaultPresencePenalty = $1.defaultPresencePenalty },
                f("defaultReasoningBudget") { $0.defaultReasoningBudget = $1.defaultReasoningBudget },
                // The next three have no row on this screen (thinking lives on
                // the chat toolbar, the per-request spec-decode overrides
                // duplicate the Speculative Decoding toggles) — but they're
                // per-request semantics, so this is their home.
                f("defaultEnableThinking") { $0.defaultEnableThinking = $1.defaultEnableThinking },
                f("perRequestEnablePLD") { $0.perRequestEnablePLD = $1.perRequestEnablePLD },
                f("perRequestEnableDrafter") { $0.perRequestEnableDrafter = $1.perRequestEnableDrafter },
            ]

        case .voice:
            return [
                f("voiceClonePath") { $0.voiceClonePath = $1.voiceClonePath },
                f("voiceCloneEnabled") { $0.voiceCloneEnabled = $1.voiceCloneEnabled },
                f("voiceCloneLabel") { $0.voiceCloneLabel = $1.voiceCloneLabel },
                f("customVoice") { $0.customVoice = $1.customVoice },
                f("voiceEngine") { $0.voiceEngine = $1.voiceEngine },
                f("kokoroVoice") { $0.kokoroVoice = $1.kokoroVoice },
                f("lfm3Voice") { $0.lfm3Voice = $1.lfm3Voice },
                f("wakePhrase") { $0.wakePhrase = $1.wakePhrase },
                f("voiceSilenceTimeout") { $0.voiceSilenceTimeout = $1.voiceSilenceTimeout },
                f("thinkingSound") { $0.thinkingSound = $1.thinkingSound },
                f("transcribeEngine") { $0.transcribeEngine = $1.transcribeEngine },
                f("dictation") { $0.dictation = $1.dictation },
                f("transcriptNotesModel") { $0.transcriptNotesModel = $1.transcriptNotesModel },
                f("transcriptAutoStopMinutes") { $0.transcriptAutoStopMinutes = $1.transcriptAutoStopMinutes },
                f("transcriptAutoStartCamera") { $0.transcriptAutoStartCamera = $1.transcriptAutoStartCamera },
            ]

        case .sandbox:
            return [
                f("sandbox") { $0.sandbox = $1.sandbox },
                // Agent behavior rather than sandboxing, but this is the pane
                // that holds it — and every field needs exactly one owner.
                f("toolsOnlyWhenAsked") { $0.toolsOnlyWhenAsked = $1.toolsOnlyWhenAsked },
            ]

        case .messaging:
            return [
                // The bot token is the one thing a reset must NOT take: only
                // @BotFather can reissue it, and nothing on this Mac can
                // re-derive it. Same carve-out the global reset has always made.
                f("telegram") { current, fresh in
                    let token = current.telegram.botToken
                    current.telegram = fresh.telegram
                    current.telegram.botToken = token
                },
            ]
        }
    }

    private static func f(_ name: String,
                          _ apply: @escaping (inout ServerOptions, ServerOptions) -> Void) -> SettingsFieldReset {
        SettingsFieldReset(name: name, apply: apply)
    }

    /// Does this section have anything of its own to restore? A Reset button on
    /// a section with no fields would be a button that lies.
    static func isResettable(_ category: SettingsCategory) -> Bool {
        !fields(for: category).isEmpty
    }

    /// Restore one section's fields; every other field is left exactly as it is.
    static func apply(_ category: SettingsCategory, to current: ServerOptions) -> ServerOptions {
        let fresh = ServerOptions()
        var out = current
        for field in fields(for: category) {
            field.apply(&out, fresh)
        }
        return out
    }

    /// Restore everything — the original whole-screen behavior, Telegram token kept.
    static func applyAll(to current: ServerOptions) -> ServerOptions {
        ServerOptions.resetToDefaults(preserving: current)
    }

    /// Apply whatever the sidebar has selected.
    static func apply(_ selection: SettingsSelection, to current: ServerOptions) -> ServerOptions {
        switch selection {
        case .all:                 return applyAll(to: current)
        case .category(let c):     return apply(c, to: current)
        }
    }

    // MARK: - Copy (the scope has to be stated BEFORE anything is wiped)

    static func buttonLabel(_ selection: SettingsSelection) -> String {
        switch selection {
        case .all:
            return L10n.text("Reset All Settings")
        case .category(let c):
            return L10n.format("Reset %@", L10n.text(c.sidebarLabel))
        }
    }

    static func confirmTitle(_ selection: SettingsSelection) -> String {
        switch selection {
        case .all:
            return L10n.text("Reset ALL settings to defaults?")
        case .category(let c):
            return L10n.format("Reset %@ to defaults?", L10n.text(c.sidebarLabel))
        }
    }

    static func confirmMessage(_ selection: SettingsSelection) -> String {
        switch selection {
        case .all:
            return L10n.text("This resets every section — Server, Speculative Decoding, Performance, Generation Defaults, Voice, Agent Sandbox and Messaging — not just the one you're looking at. Your Telegram bot token is kept, since only @BotFather can reissue it. Generation defaults apply to the next request; launch flags apply after Restart Now.")
        case .category(let c):
            let section = L10n.text(c.sidebarLabel)
            if c == .requestDefaults {
                return L10n.format("This resets only the %@ section. Every other section is left untouched. Generation defaults apply to the next request without a restart. Per-model rules are kept.", section)
            }
            if c == .messaging {
                return L10n.format("This resets only the %@ section. Every other section is left untouched. Your Telegram bot token is kept, since only @BotFather can reissue it. The running server keeps its current flags until you hit Restart Now.", section)
            }
            return L10n.format("This resets only the %@ section. Every other section is left untouched. The running server keeps its current flags until you hit Restart Now.", section)
        }
    }
}
