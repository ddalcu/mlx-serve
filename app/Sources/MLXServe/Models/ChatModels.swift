import Foundation

/// How hard the model thinks while the Think toggle is on — the wire's own
/// `reasoning_effort` values. Picked from the brain disc's right-click menu,
/// per session like the toggle itself.
enum ReasoningEffort: String, Codable, CaseIterable, Identifiable, Sendable {
    case low, medium, high
    var id: String { rawValue }
    var label: String { rawValue.capitalized }
}

struct ChatSession: Identifiable, Codable {
    let id: UUID
    var title: String
    var messages: [ChatMessage]
    var createdAt: Date
    var updatedAt: Date
    var mode: ChatMode
    var workingDirectory: String?
    /// The attached document folder (mini RAG), persisted so the index can be
    /// rebuilt after a relaunch. The matching security-scoped bookmark
    /// (`SecurityScopedBookmark.attachedFolderName(id)`) is what keeps the path
    /// reachable under the App Sandbox once the NSOpenPanel grant is gone.
    var attachedFolderPath: String?
    /// Non-nil marks this session as the transient vehicle for an unattended task
    /// run (see TaskScheduler). Such sessions are filtered out of the chat sidebar
    /// and never persisted by `ChatStore` — their transcript lives under
    /// ~/.mlx-serve/tasks/<taskId>/<runId>/transcript.json instead.
    var taskRunId: UUID?
    /// True marks this as a transient vehicle for an external messaging bridge
    /// (e.g. the Telegram bot). Like task-run sessions these are kept out of the
    /// chat sidebar and never persisted by `ChatStore` — the conversation
    /// lives on the messaging platform, not in the app's chat list.
    var isExternalBridge: Bool
    /// Per-session toolbar toggles. Persisted here (not as view `@State` or the
    /// app-global `mcpMode`) so each chat tab remembers its own Think/MCP choice
    /// across tab switches and relaunches — `mode` already does the same for the
    /// Agent toggle. See PerSessionUIStateTests.
    var enableThinking: Bool
    /// The brain disc's right-click pick: `reasoning_effort` for this chat's
    /// turns while thinking is on.
    var reasoningEffort: ReasoningEffort
    var useMCP: Bool
    // The composer's create mode (`createMode`) is retired: sessions saved by
    // builds that had it simply carry a key this decoder no longer asks for.
    /// The agent (persona) this tab is talking to; nil = none, i.e. the app's own
    /// defaults and today's behavior. Per-session like the toggles above — the
    /// detail view is REUSED across tabs, so an app-wide "active agent" would
    /// leak between conversations. Switching applies to subsequent turns only.
    var agentId: UUID?
    /// Tools this chat has switched OFF in the Tools menu, by wire name.
    var disabledTools: [String]
    /// Its sidebar group (nil = the root) and dragged position (`SidebarChatRows.Placement`).
    var groupId: UUID?
    var sidebarPosition: Int?

    init(title: String = "New Chat") {
        self.id = UUID()
        self.title = title
        self.messages = []
        self.createdAt = Date()
        self.updatedAt = Date()
        self.mode = .chat
        self.workingDirectory = ChatSession.defaultWorkingDirectory
        self.attachedFolderPath = nil
        self.taskRunId = nil
        self.isExternalBridge = false
        self.enableThinking = false
        self.reasoningEffort = .low
        self.useMCP = false
        self.agentId = nil
        self.disabledTools = []
        self.groupId = nil
        self.sidebarPosition = nil
    }

    /// Resolve stored names to tools, silently dropping any this build no longer
    /// has. An unknown name must never be allowed to match something else.
    static func disabledToolKinds(_ names: [String]) -> Set<AgentToolKind> {
        Set(names.compactMap(AgentToolKind.init(rawValue:)))
    }

    enum CodingKeys: String, CodingKey, CaseIterable {
        case id, title, messages, createdAt, updatedAt, mode, workingDirectory, attachedFolderPath, taskRunId, isExternalBridge, enableThinking, useMCP, agentId
        case disabledTools
        case reasoningEffort
        case groupId, sidebarPosition
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        title = try c.decode(String.self, forKey: .title)
        messages = try c.decode([ChatMessage].self, forKey: .messages)
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        updatedAt = try c.decode(Date.self, forKey: .updatedAt)
        mode = try c.decodeIfPresent(ChatMode.self, forKey: .mode) ?? .chat
        taskRunId = try c.decodeIfPresent(UUID.self, forKey: .taskRunId)
        isExternalBridge = try c.decodeIfPresent(Bool.self, forKey: .isExternalBridge) ?? false
        // Backfill: sessions saved before the per-session Think/MCP toggles
        // existed come back with the keys absent → default both off.
        enableThinking = try c.decodeIfPresent(Bool.self, forKey: .enableThinking) ?? false
        // Absent (older builds) and unknown (a future build's level) both read
        // as the default rather than failing the whole session's decode.
        reasoningEffort = (try c.decodeIfPresent(String.self, forKey: .reasoningEffort))
            .flatMap(ReasoningEffort.init(rawValue:)) ?? .low
        useMCP = try c.decodeIfPresent(Bool.self, forKey: .useMCP) ?? false
        // Absent (every session saved before agents existed) → no agent → the
        // app defaults, unchanged on upgrade.
        agentId = try c.decodeIfPresent(UUID.self, forKey: .agentId)
        // Backfill: sessions saved before workingDirectory had a default come back as nil. Anchor them
        // at ~/.mlx-serve/workspace so the agent's tools and MCP servers both have a sane default.
        let decoded = try c.decodeIfPresent(String.self, forKey: .workingDirectory)
        workingDirectory = decoded ?? ChatSession.defaultWorkingDirectory
        // Sessions saved before attach-a-folder persisted simply have none.
        attachedFolderPath = try c.decodeIfPresent(String.self, forKey: .attachedFolderPath)
        // Absent (every session saved before the Tools menu) → nothing disabled,
        // i.e. exactly the behaviour that build had.
        disabledTools = try c.decodeIfPresent([String].self, forKey: .disabledTools) ?? []
        groupId = try c.decodeIfPresent(UUID.self, forKey: .groupId)
        sidebarPosition = try c.decodeIfPresent(Int.self, forKey: .sidebarPosition)
    }

    /// Shared default cwd for all chat sessions — a SETTING since 2026-07-20
    /// (Settings → Agent Sandbox), UserDefaults-backed with the historical
    /// `~/.mlx-serve/workspace` as fallback. Same value feeds CLILauncher,
    /// AgentEngine, MCPManager.resolveWorkingDirectory and
    /// `AgentSandbox.fallbackSharedRoot` — change it through
    /// `AppState.setDefaultAgentWorkspace`, which also retargets sessions
    /// still on the old default and remounts a live sandbox guest.
    static let defaultWorkspaceDefaultsKey = "agentDefaultWorkspace"

    static var defaultWorkingDirectory: String { defaultWorkingDirectory(defaults: .standard) }

    static var builtinDefaultWorkingDirectory: String {
        NSString(string: "~/.mlx-serve/workspace").expandingTildeInPath
    }

    static func defaultWorkingDirectory(defaults: UserDefaults) -> String {
        let stored = defaults.string(forKey: defaultWorkspaceDefaultsKey)
        let path = (stored?.isEmpty == false) ? stored! : builtinDefaultWorkingDirectory
        // The folder must exist so agent tools can use it immediately (idempotent).
        try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
        return path
    }

    /// nil (or empty) restores the builtin default.
    static func setDefaultWorkingDirectory(_ path: String?, defaults: UserDefaults = .standard) {
        if let path, !path.isEmpty {
            defaults.set(path, forKey: defaultWorkspaceDefaultsKey)
        } else {
            defaults.removeObject(forKey: defaultWorkspaceDefaultsKey)
        }
    }

    /// Sessions still on the OLD default follow a default change (the chat
    /// toolbar's folder tooltip stays in sync with Settings); a per-session
    /// pick — or an unset wd — is never overridden.
    static func retargeted(_ sessions: [ChatSession], from old: String, to new: String) -> [ChatSession] {
        guard old != new else { return sessions }
        return sessions.map { session in
            var session = session
            if session.workingDirectory == old { session.workingDirectory = new }
            return session
        }
    }
}

/// A tool call made by the assistant, stored on the assistant message for history replay.
struct SerializedToolCall: Codable, Equatable {
    let id: String
    let name: String
    let arguments: String // JSON string
}

/// An image on a message.
///
/// The bytes are NOT persisted: `CodingKeys` carries `id` and `path` only, and
/// a decode reads the picture back from the file. Uploads used to ride
/// `chat-history.json` as base64, which measured 97% of an ordinary
/// conversation's file.
struct ChatImage: Identifiable, Codable, Equatable {
    let id: UUID
    /// The file under `~/.mlx-serve/attachments/`, when there is one.
    ///
    /// Optional so a history written before attachments moved to disk still
    /// DECODES: its `data` key is simply unknown here and `path` is absent, so
    /// the record survives and only its picture is gone. A required field would
    /// throw instead, and `ChatStore` would leave the whole message out.
    ///
    /// Also nil for bytes that were never meant to outlive the turn: a Telegram
    /// photo, whose session is never persisted at all, and a `browse`
    /// screenshot, which no reopened conversation reads or draws.
    var path: String?
    /// The picture itself, for this run of the app. Empty when the file is gone.
    var data: Data

    enum CodingKeys: String, CodingKey { case id, path }

    init(data: Data, path: String? = nil) {
        self.id = UUID()
        self.data = data
        self.path = path
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        path = try c.decodeIfPresent(String.self, forKey: .path)
        data = path.flatMap(AttachmentStore.read) ?? Data()
    }

    /// Sniffed, not assumed: an attachment we encoded ourselves is PNG, and
    /// labelling PNG bytes as JPEG is the kind of lie that works until it
    /// doesn't.
    var base64URL: String {
        let b = [UInt8](data.prefix(4))
        let isPNG = b.count >= 4 && b[0] == 0x89 && b[1] == 0x50 && b[2] == 0x4E && b[3] == 0x47
        return "data:image/\(isPNG ? "png" : "jpeg");base64,\(data.base64EncodedString())"
    }
}

enum ThinkingDuration {

    /// While it runs: the reply's token count so far. Shown from the second
    /// token, so there is no singular to spell.
    static func liveLabel(tokens: Int) -> String {
        tokens > 1 ? L10n.format("Thinking · %lld tokens", tokens) : L10n.text("Thinking")
    }

    /// "Thinking" until measured, then "Thinking took 2 minutes 7 seconds".
    static func label(seconds: Double?) -> String {
        guard let seconds, seconds >= 1 else { return "Thinking" }
        let total = Int(seconds.rounded())
        let minutes = total / 60
        let remainder = total % 60

        if minutes == 0 { return "Thinking took \(plural(remainder, "second"))" }
        if remainder == 0 { return "Thinking took \(plural(minutes, "minute"))" }
        return "Thinking took \(plural(minutes, "minute")) \(plural(remainder, "second"))"
    }

    private static func plural(_ n: Int, _ unit: String) -> String {
        "\(n) \(unit)\(n == 1 ? "" : "s")"
    }
}

/// A generated media file attached to a message BY REFERENCE.
struct ChatMediaRef: Codable, Equatable, Identifiable {
    enum Kind: String, Codable { case image, audio, video }

    var kind: Kind
    var path: String
    /// What was asked for — the caption under the player, and what makes a bare
    /// filename in a months-old transcript mean something.
    var prompt: String

    var id: String { path }
    var filename: String { (path as NSString).lastPathComponent }
    var exists: Bool { FileManager.default.fileExists(atPath: path) }
}

/// An audio clip attached to a message. `pcm` holds raw little-endian float32
/// mono samples at 16 kHz — the format the Gemma 4 12B unified audio embedder
/// frames into 640-sample tokens. Decoded client-side by `AudioPreprocessor`.
///
/// The samples are NOT persisted: like `ChatImage`, the history carries `id`,
/// `name` and `path`, and a decode reads the clip back from its WAV file
/// (`AudioClipFile`). A history from before, or a file since gone, decodes
/// with empty `pcm` rather than throwing, for the same reason as the image.
struct ChatAudio: Identifiable, Codable, Equatable {
    let id: UUID
    let name: String   // original filename, for the attachment chip
    /// The WAV under `~/.mlx-serve/attachments/`, when there is one.
    var path: String?
    var pcm: Data       // float32-LE 16 kHz mono samples; empty when the file is gone

    enum CodingKeys: String, CodingKey { case id, name, path }

    init(name: String, pcm: Data, path: String? = nil) {
        self.id = UUID()
        self.name = name
        self.pcm = pcm
        self.path = path
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        path = try c.decodeIfPresent(String.self, forKey: .path)
        pcm = path.flatMap { FileManager.default.contents(atPath: $0) }
            .flatMap { AudioClipFile.decode(wav: $0) } ?? Data()
    }

    /// Number of decoded samples (4 bytes each) and the clip's duration.
    var sampleCount: Int { pcm.count / 4 }
    var durationSeconds: Double { Double(sampleCount) / 16_000.0 }
}

/// A video attached to a message. `frames` are JPEG bytes sampled evenly
/// across the whole clip (`VideoPreprocessor.extractFrames`) — Qwen3-VL-family
/// models are the only ones that read video input, and the server decodes each
/// frame the same way it decodes a plain `image_url` (no video codec exists
/// anywhere in mlx-serve, so frame extraction is the client's job).
struct ChatVideo: Identifiable, Codable, Equatable {
    let id: UUID
    let name: String // original filename, for the attachment chip
    /// The folder of frame JPEGs under `~/.mlx-serve/attachments/`, when there is one.
    var path: String?
    var frames: [Data] // JPEG bytes, one per sampled frame; empty when the folder is gone

    enum CodingKeys: String, CodingKey { case id, name, path }

    init(name: String, frames: [Data], path: String? = nil) {
        self.id = UUID()
        self.name = name
        self.frames = frames
        self.path = path
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        path = try c.decodeIfPresent(String.self, forKey: .path)
        frames = path.map { AttachmentStore.videoFrames(at: $0) } ?? []
    }

    var frameCount: Int { frames.count }
}

struct ChatMessage: Identifiable, Codable, Equatable {
    var contextCheckpoint: ContextCheckpoint? = nil
    let id: UUID
    var role: Role
    var content: String
    var reasoningContent: String?
    var isStreaming: Bool
    let timestamp: Date
    var agentPlan: AgentPlan?
    var toolResults: [StepResult]?
    var isAgentSummary: Bool
    var promptTokens: Int?
    var completionTokens: Int?
    var tokensPerSecond: Double?
    /// Seconds from the message's timestamp to the first content delta
    /// (includes prefill). Absent in older histories.
    var thinkingSeconds: Double?
    var toolCallId: String?   // For tool response messages
    var toolName: String?     // For tool response messages
    var toolCalls: [SerializedToolCall]? // Tool calls made BY this assistant message
    var images: [ChatImage]?  // Images attached to this message
    var videos: [ChatVideo]?  // Videos attached to this message
    var audio: [ChatAudio]?   // Audio clips attached to this message
    // Generated media attached BY PATH (see ChatMediaRef) — the tracks and clips
    // the in-chat media tools produce. Absent on every message saved before they
    // existed, and tolerated as absent forever.
    var media: [ChatMediaRef]? = nil
    // When true, the message is kept visible in the UI (e.g. preserved reasoning
    // from a cut-off or pad-only retry) but excluded from API history so it
    // can't confuse subsequent iterations of the agent loop.
    var failedRetry: Bool = false
    // Background-process handles (bg1, bg2, …) started by this tool-call round.
    // Drives the inline kill X on the tool-call card. Persisted, but resolves to
    // no live process after a restart (the registry isn't persisted).
    var processHandles: [String]? = nil
    // Set when this message is a FAILURE notice rather than model output — the
    // transcript renders it as a card (with "Increase Context Size" when the
    // prompt overflowed) instead of the old `[Error: …]` text, which read as
    // something the model itself had said.
    var errorNotice: ChatErrorNotice? = nil
    // Set when the reply was cut (max_tokens / repetition loop). Rendered as a
    // footnote under the bubble, NEVER appended into `content` — content rides
    // back to the model as history, and the old in-content banner taught it
    // the warning text. Absent forever on messages saved before the field.
    var truncationNotice: TruncationNotice.Notice? = nil
    /// Every generated version of this reply, oldest first, populated only
    /// once it has been regenerated at least once. `content` mirrors the
    /// selected one — the transcript, the history builder and every existing
    /// reader keep reading `content` and never learn this field exists.
    var revisions: [MessageRevision] = []
    var activeRevision: Int = 0
    var isLegacyFailure: Bool { role == .assistant && content.contains("couldn't generate a response") }

    enum Role: String, Codable {
        case system, user, assistant
    }

    init(role: Role, content: String, reasoningContent: String? = nil) {
        self.id = UUID()
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
        self.isStreaming = false
        self.timestamp = Date()
        self.agentPlan = nil
        self.toolResults = nil
        self.isAgentSummary = false
    }

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoningContent, isStreaming, timestamp
        case contextCheckpoint
        case agentPlan, toolResults, isAgentSummary
        case promptTokens, completionTokens, tokensPerSecond, thinkingSeconds
        case toolCallId, toolName, toolCalls, images, videos, audio, failedRetry, processHandles
        case errorNotice, media, truncationNotice, revisions, activeRevision
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        role = try c.decode(Role.self, forKey: .role)
        contextCheckpoint = try c.decodeIfPresent(ContextCheckpoint.self, forKey: .contextCheckpoint)
        content = try c.decode(String.self, forKey: .content)
        reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
        isStreaming = try c.decode(Bool.self, forKey: .isStreaming)
        timestamp = try c.decode(Date.self, forKey: .timestamp)
        agentPlan = try c.decodeIfPresent(AgentPlan.self, forKey: .agentPlan)
        toolResults = try c.decodeIfPresent([StepResult].self, forKey: .toolResults)
        isAgentSummary = try c.decodeIfPresent(Bool.self, forKey: .isAgentSummary) ?? false
        promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens)
        completionTokens = try c.decodeIfPresent(Int.self, forKey: .completionTokens)
        tokensPerSecond = try c.decodeIfPresent(Double.self, forKey: .tokensPerSecond)
        thinkingSeconds = try c.decodeIfPresent(Double.self, forKey: .thinkingSeconds)
        toolCallId = try c.decodeIfPresent(String.self, forKey: .toolCallId)
        toolName = try c.decodeIfPresent(String.self, forKey: .toolName)
        toolCalls = try c.decodeIfPresent([SerializedToolCall].self, forKey: .toolCalls)
        images = try c.decodeIfPresent([ChatImage].self, forKey: .images)
        videos = try c.decodeIfPresent([ChatVideo].self, forKey: .videos)
        audio = try c.decodeIfPresent([ChatAudio].self, forKey: .audio)
        media = try c.decodeIfPresent([ChatMediaRef].self, forKey: .media)
        failedRetry = try c.decodeIfPresent(Bool.self, forKey: .failedRetry) ?? false
        processHandles = try c.decodeIfPresent([String].self, forKey: .processHandles)
        errorNotice = try c.decodeIfPresent(ChatErrorNotice.self, forKey: .errorNotice)
        // Tolerant: a cause this build doesn't know must not fail the message.
        truncationNotice = (try? c.decodeIfPresent(TruncationNotice.Notice.self, forKey: .truncationNotice)) ?? nil
        // Tolerant, like every other optional here: a session written by an
        // older build has neither key and decodes as an ordinary reply.
        revisions = (try? c.decodeIfPresent([MessageRevision].self, forKey: .revisions)) ?? []
        activeRevision = (try? c.decodeIfPresent(Int.self, forKey: .activeRevision)) ?? 0
    }
}

struct ModelInfo: Equatable {
    // This request alias shares the same weights and takes no extra resident model slot.
    var glpID: String? = nil
    var name: String
    var quantBits: Int
    var layers: Int
    var hiddenSize: Int
    var vocabSize: Int
    /// Effective context length the running server is using right now —
    /// `max_context_size` if --ctx-size was passed, else the memory-bounded
    /// safe ceiling. Shifts when the user changes Settings → restarts.
    var contextLength: Int
    /// The model's own `max_position_embeddings` from config.json, capped
    /// only by what the architecture supports. Stable across server restarts;
    /// use this for UI like the "Model max" pill in Settings.
    var modelMaxTokens: Int
    /// The rope recipe the serving plugin advertises for this model (`meta.yarn`): the JSON document to merge as
    /// the model's `config_overrides`, and the context it resolves to. Only a loaded model carries it, and only
    /// the plugin knows which arch scales and how far — the app renders it and invents nothing.
    var yarnOverrides: String? = nil
    var yarnWindow: Int = 0
    /// `model_type` from config.json — "gemma4", "qwen3_5_moe", "llama", etc.
    /// Empty string when talking to a pre-drafter-UX server build.
    var architecture: String = ""
    /// Which backend serves this entry, as the server reports it
    /// (`meta.engine`: "mlx" | "llama" | "gguf" — "gguf" is an
    /// unloaded GGUF stub whose engine is only decided at load). Empty on
    /// servers that pre-date the field → `engine` falls back to inferring
    /// from `architecture`.
    var engineName: String = ""
    /// True when the model has any MoE (sparse expert) layers. Drives the
    /// soft-warning pill in Settings → Drafter, since drafter regresses on
    /// MoE targets at single-stream batch=1.
    var isMoE: Bool = false
    /// True when the model advertises the `audio` capability (Gemma 4 12B
    /// unified). Gates the mic button + audio-file attachment in chat — other
    /// models silently ignore audio, so we only surface it where it works.
    var supportsAudio: Bool = false
    /// True when the model advertises the `vision` capability (a SigLIP-style
    /// encoder is loaded) — `false` for text-only models AND when the server
    /// was launched with `--no-vision`. The Telegram bridge reads this to
    /// decide whether to forward an incoming photo or refuse it.
    var supportsVision: Bool = false
    /// True when the model advertises `video` in `input_modalities` (Qwen3-VL-
    /// family checkpoints that declare `video_token_id` alongside vision).
    /// Never true without `supportsVision` also being true — video piggybacks
    /// the same vision tower. Gates the video-attach option in chat.
    var supportsVideo: Bool = false
    /// True when the model advertises the `embeddings` capability (encoder-
    /// only BERT entries, loaded or stub). DocumentIndex uses this to pick a
    /// GPU embedder for folder indexing.
    var supportsEmbeddings: Bool = false
    /// True when the model answers in speech itself (`output_modalities` holds `audio`: LFM3-Audio, Omni). Voice
    /// mode then sends what the user said and plays what the model says, instead of dictation + a system voice.
    var speaks: Bool = false
    /// The voices a model that speaks answers in (`<language>-<female|male>`), as its row lists them.
    var voices: [String] = []
    /// Raw `capabilities` array as the server sent it ("chat", "vision",
    /// "image", "video", "audio", "embeddings", …). `slotKind` classifies a
    /// registry entry into a tray slot from these.
    var capabilities: [String] = []
    /// True when the running server was launched with `--drafter <dir>` and
    /// the drafter+target pair validated. Drives the green status pill.
    var drafterLoaded: Bool = false
    /// Absolute path passed to `--drafter` at startup. nil when the server
    /// has no drafter loaded.
    var drafterPath: String? = nil
    /// The loaded drafter's kind, read from its `config.json` (nil: none, or not on this Mac).
    var drafterStone: GemStone? = nil
    /// True when the model dir shipped an `mtp/weights.safetensors` sidecar and
    /// the server loaded the native multi-token-prediction head. Drives the
    /// "+MTP" speedup badge under the model name in the tray.
    var mtpLoaded: Bool = false
    var qwen4Prefill: Qwen4Prefill?
    /// `meta.mtp_available`: the checkpoint ships an MTP head. nil on older servers.
    var mtpAvailable: Bool? = nil
    /// `meta.spec_exact`: drafted output is byte-identical to serial decoding. nil on older servers.
    var specExact: Bool? = nil
    /// `meta.kv_quant`: "off" | "4" | "8" | … — the width THIS model stores at. Empty on older servers.
    var kvQuant: String = ""
    /// Plan 05 Phase G — multi-model fields. All optional so older
    /// servers (single-model) still decode without these.
    /// Whether this entry currently holds resident weights.
    var loaded: Bool = true
    /// Entry state from the registry: "ready" | "unloaded" | "loading" |
    /// "error" | "evicting". nil on pre-Phase-D servers.
    var state: String? = nil
    /// Approximate bytes resident in GPU memory; 0 for unloaded entries.
    var bytesResident: UInt64 = 0
    /// Sum of *.safetensors sizes on disk; nil when scan failed or
    /// pre-Phase-E server.
    var bytesOnDisk: UInt64? = nil

    /// Model-author sampling recommendations from the model's
    /// `generation_config.json` (Qwen 3.6: top_k 20 / top_p 0.95; Gemma 4:
    /// top_k 64 / top_p 0.95). nil when the model ships no recommendation or
    /// the server pre-dates this field. Settings shows these as guidance pills
    /// next to the per-request sampling sliders — the model behaves best near
    /// these values. Note the running server already falls back to them when a
    /// request omits the param AND no launch flag overrides (top_k=0 case).
    var recTemperature: Double? = nil
    var recTopP: Double? = nil
    var recTopK: Int? = nil

    /// Set when this entry is a LAN-discovered model hosted by another Mac
    /// (the server badges remote entries with `lan_peer`; their ids are
    /// `<model>@<peer>` and requests are proxied to that host). nil = local.
    var lanPeer: String? = nil
    /// Set when this entry is a configured upstream provider (`provider`
    /// badge, `src/host/api/providers.zig`). Routing is identical to a LAN peer — the
    /// id is `<model>@<name>` and the server proxies — so `lanPeer` is set
    /// too; this field only decides the picker heading and the label.
    var provider: String? = nil
    /// `agent_budget`: what an agent CLI declares for this model, as the server
    /// computes it (`src/host/launch/budget.zig`). nil on a non-chat row or an older server.
    var agentBudget: AgentBudget.Budget? = nil
    /// `modality`: a media row's create pane ("image", "speech", "music", "sound",
    /// "video", "3d", "decisions", "diarization", "motion"); nil for a language model.
    var modality: String? = nil
    /// `engines`: what can serve this pack ("mlx", "ane", "llama") — the
    /// Model Settings engine picker's choices. Empty on older servers.
    var engines: [String] = []
    /// `stream_experts`: the routed experts Model Settings can stream from SSD; nil when the pack cannot.
    var expertBank: ExpertBank? = nil
    /// `splash_draft`: the download that would move this pack to Splash; nil when none would.
    var splashDraft: SplashDraftOffer? = nil

    /// Whether this LAN-mirrored entry serves `capability` — the tray
    /// empty-state and the "On Your Network" pickers count through this, not
    /// raw `capabilities`. Empty capabilities on a LAN entry means a peer
    /// running pre-26.7.11: those servers rendered a loaded GGUF (embedded
    /// engine, no chat_template in the header) with
    /// capabilities:[], so the tray said "No models yet" while the user was
    /// chatting on the peer's model. Media entries always advertise their
    /// modality, so empty counts as chat and nothing else.
    func lanAdvertises(_ capability: String) -> Bool {
        guard lanPeer != nil else { return false }
        // "audio" is the MODALITY, and the server advertises a music backend
        // ADDITIVELY as ["audio","music"] on both the ready and stub paths
        // (src/host/http/server.zig) — so a peer running ACE-Step or MiniMax Music 3
        // matched the Voice pane's "audio" ask and offered itself as a TTS
        // voice. Speech is audio-and-not-music; the Music pane's own "music"
        // ask was already exact, because no TTS backend advertises it.
        if capability == "speech" {
            if let modality { return modality == "speech" }
            return capabilities.contains("audio")
                && !capabilities.contains("music")
                && !capabilities.contains("sound")
                && !capabilities.contains("chat")
        }
        if capabilities.contains(capability) { return true }
        return capability == "chat" && capabilities.isEmpty
    }

    /// "model · peer" — the picker label for a LAN entry (`name` carries the
    /// raw `<model>@<peer>` routing id, which is what requests must send).
    var lanDisplayName: String {
        guard let at = name.lastIndex(of: "@") else { return name }
        return "\(name[name.startIndex..<at]) · \(name[name.index(after: at)...])"
    }

    /// Which backend serves this model — drives the engine-aware Settings UI
    /// so toggles that don't apply (e.g. MLX `--kv-quant` on a GGUF target)
    /// are hidden instead of silently no-op'ing. The server's own
    /// `meta.engine` report wins; the `architecture` inference is the legacy
    /// fallback for servers that pre-date the field.
    var engine: ServerEngine {
        switch engineName {
        case "mlx": return .mlx
        case "mlx-gguf": return .mlxGguf
        case "llama", "gguf": return .llama
        case "sushi": return .sushi
        case "splash": return .splash
        default: break // pre-field server or unknown future value → infer
        }
        switch architecture {
        case "gguf": return .llama
        default: return .mlx
        }
    }

    /// Short "speedup active" badge for the tray under the model name, or nil
    /// when no speculative-decoding head is loaded. Mirrors server dispatch:
    /// DFlash-family drafter > MTP > Gemma assistant, so at most one shows.
    /// PLD is not badged: it is content-adaptive, not a loaded asset.
    var specDecodeBadge: String? {
        if let stone = drafterStone, stone != .ruby { return stone.badge }
        if mtpLoaded { return "+MTP" }
        if drafterLoaded { return "+Drafter" }
        return nil
    }

    /// The engine serving it, for the tray's badge.
    var engineBadge: String {
        switch engineName {
        case "ane": return "ANE"
        case "plugin": return "Plugin"
        default: break
        }
        switch engine {
        case .mlx: return "MLX"
        case .llama: return "GGUF"
        case .mlxGguf: return "MLX GGUF"
        case .sushi: return "Sushi"
        case .splash: return "Splash"
        }
    }

    /// Accent color category shared by tray and My Models engine chips.
    enum EngineBadgeTone: Equatable { case neutral, purple, cyan, orange }

    static func engineBadgeTone(for badge: String) -> EngineBadgeTone {
        switch badge {
        case "ANE": return .purple
        case "Splash": return .cyan
        case "Sushi": return .orange
        default: return .neutral
        }
    }

    var engineBadgeTone: EngineBadgeTone { Self.engineBadgeTone(for: engineBadge) }

    /// "KV4" / "KV8" while this model stores a quantized KV cache.
    var kvBadge: String? {
        switch kvQuant {
        case "4": "KV4"
        case "8", "sym8gs16": "KV8"
        default: nil
        }
    }

    /// Whether this entry can answer a chat request at all. A generator
    /// advertises only its OUTPUT modality ("image" / "video" / "audio") and an
    /// encoder only "embeddings"; a multimodal chat model advertises "chat"
    /// alongside its input modalities, so `slotKind` already draws this line —
    /// including the "no capabilities at all" tolerance for pre-Phase-G servers
    /// and loaded GGUFs.
    var servesChat: Bool { slotKind == .chat }

    /// Classify a registry entry into a tray slot from its capabilities.
    /// "chat" wins first: a multimodal chat model also advertises "vision"/
    /// "audio" (input modalities), while gen engines advertise ONLY their
    /// output modality ("image" / "video" / "audio").
    var slotKind: ModelSlotKind {
        if capabilities.contains("chat") { return .chat }
        if capabilities.contains("video") { return .videoGen }
        if capabilities.contains("image") { return .imageGen }
        if capabilities.contains("audio") { return .audioGen }
        if supportsEmbeddings || capabilities.contains("embeddings") { return .embedding }
        return .chat
    }
}

/// What a resident registry entry is FOR — drives the icon + label on the
/// tray's model slots (chat model vs image/video/audio generator).
enum ModelSlotKind {
    case chat, imageGen, videoGen, audioGen, embedding

    var icon: String {
        switch self {
        case .chat:      return "bubble.left.and.bubble.right"
        case .imageGen:  return "photo"
        case .videoGen:  return "film"
        case .audioGen:  return "waveform"
        case .embedding: return "doc.text.magnifyingglass"
        }
    }

    var label: String {
        switch self {
        case .chat:      return "Chat"
        case .imageGen:  return "Image generation"
        case .videoGen:  return "Video generation"
        case .audioGen:  return "Audio generation"
        case .embedding: return "Embeddings"
        }
    }
}

/// Which embedded engine is serving the active model. The mlx-serve binary
/// picks this at load time based on the model file/dir layout (`.gguf` →
/// llama.cpp; `.safetensors` dir → MLX), so the Swift app reads
/// `ModelInfo.engine` to decide which knobs are relevant. The Settings UI
/// uses this to show MLX-only sections (PLD/drafter/KV-quant) only when
/// they actually do something, and to surface a GGUF-specific section
/// (--llama-kv-quant / --llama-cache-entries) when llama.cpp is active.
enum ServerEngine: String, CaseIterable {
    /// MLX safetensors path (default).
    case mlx
    /// Embedded llama.cpp engine (any `.gguf`).
    case llama
    /// A `.gguf` served on the MLX path by lib/mlx-serve-gguf (`--mlx-gguf`).
    case mlxGguf
    /// An STQ pack on Sushi's bundled engine: context, template and sampling apply; no MLX knob does.
    case sushi
    /// Splash's bundled Metal 4 + DFlash2 engine on M3+ / macOS 26.4+.
    case splash

    /// The MLX forward, whatever the weights' container: MLX-only knobs
    /// (spec decode, kv-quant, prefix cache) apply here.
    var isMlxPath: Bool { self == .mlx || self == .mlxGguf }
}

/// The `/props` "batching" object: does the loaded model share one decode
/// forward across concurrent requests, and why not when it does not.
struct BatchingInfo: Equatable {
    var supported: Bool
    var reason: String
    var maxGroup: Int

    static func parse(_ json: [String: Any]) -> BatchingInfo? {
        guard let obj = json["batching"] as? [String: Any],
              let supported = obj["supported"] as? Bool else { return nil }
        return BatchingInfo(
            supported: supported,
            reason: obj["reason"] as? String ?? "",
            maxGroup: obj["max_group"] as? Int ?? 0
        )
    }

    /// One line for the settings row. Reasons are the server's `BatchVerdict` tags.
    var label: String {
        if supported { return "Loaded model batches decode (up to \(maxGroup) requests share one forward)." }
        switch reason {
        case "no_model": return "No model loaded."
        case "embedded_engine": return "Loaded model runs on an embedded GGUF engine: concurrent requests take turns."
        default: return "Loaded model's architecture does not batch: concurrent requests take turns."
        }
    }
}

/// What the server's measured spec-decode cost model resolved for this load
/// (`/props` `"spec_cost"`, absent when `MLX_SERVE_SPEC_COST_PROBE=0` or the
/// probe declined — then the per-silicon tables applied instead).
///
/// The Settings picker shows this beside "Automatic" rather than offering a
/// second "Probe" entry: a user cannot choose between "Automatic" and "Probe"
/// without benchmarking, but they can read what Automatic landed on.
struct SpecCostInfo: Equatable {
    var mtpDepthCap: Int
    var widths: [Int]
    var msPerWidth: [Double]
    var kvMsPerToken: Double

    /// Decode the `spec_cost` object. Pure and testable; nil for a server
    /// that published none (the tables applied), which reads as "no measured
    /// width to show".
    static func parse(_ json: [String: Any]) -> SpecCostInfo? {
        guard let obj = json["spec_cost"] as? [String: Any],
              let cap = obj["mtp_depth_cap"] as? Int, cap > 0 else { return nil }
        return SpecCostInfo(
            mtpDepthCap: cap,
            widths: (obj["widths"] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? [],
            msPerWidth: (obj["ms"] as? [Any])?.compactMap { ($0 as? NSNumber)?.doubleValue } ?? [],
            kvMsPerToken: (obj["kv_ms_per_token"] as? NSNumber)?.doubleValue ?? 0
        )
    }

    /// Label for the picker's automatic entry. Names the width AND that it was
    /// measured — a bare "Automatic (6)" reads the same as a hardcoded cap.
    var automaticLabel: String {
        "Automatic (measured: \(mtpDepthCap) token\(mtpDepthCap == 1 ? "" : "s"))"
    }
}

struct MemoryInfo: Equatable {
    var activeBytes: Int64
    var peakBytes: Int64
    /// RAM available for a new allocation — the server's pre-flight number
    /// (`status.getAvailableMemBytes`): reclaimable, not "free". 0 on older
    /// server builds (tray hides the line); distinct axis from `activeBytes`.
    var availableBytes: Int64
    var maxSafeContext: Int
    /// MLX's reclaimable buffer pool — memory the server process HOLDS but is
    /// not using. A third axis again from `activeBytes` (in use) and
    /// `availableBytes` (free system RAM). Issue #110 was invisible precisely
    /// because the panel showed `activeBytes` alone: 19.6 GB on screen against
    /// 81.4 GB in Activity Monitor, with the other 61 GB parked here. 0 when the
    /// server build predates the field — the suffix is hidden then.
    var cacheBytes: Int64 = 0
    /// The weights of every loaded model (the server's residency bill, the
    /// on-disk size) and the KV cache (prefix cache + live requests). 0 on a
    /// server that predates them.
    var weightsBytes: Int64 = 0
    var kvCacheBytes: Int64 = 0
    /// The GPU working-set cap, read app-side (`SystemMetrics.gpuMemoryLimitBytes`)
    /// on the same poll; nil = unknown.
    var gpuLimitBytes: Int64? = nil

    struct GpuBreakdown: Equatable {
        let model: Int64, kvCache: Int64, working: Int64
    }

    /// `activeBytes` split into weights, the KV cache and the rest (activations).
    /// The KV is measured and comes off first; the weights figure is an estimate
    /// that can read above MLX's own counter, so it takes only what is left.
    var gpuBreakdown: GpuBreakdown? {
        guard weightsBytes > 0 else { return nil }
        let active = max(0, activeBytes)
        let kv = min(max(0, kvCacheBytes), active)
        let model = min(weightsBytes, active - kv)
        return GpuBreakdown(model: model, kvCache: kv, working: active - kv - model)
    }

    var activeFormatted: String { Self.format(activeBytes) }
    var peakFormatted: String { Self.format(peakBytes) }
    var availableFormatted: String { Self.format(availableBytes) }
    var cacheFormatted: String { Self.format(cacheBytes) }

    /// What the tray's "GPU Memory" row reads. The cache term only appears once
    /// it is big enough to explain a footprint the user would notice — a pool
    /// doing its job (a few hundred MB of buffer reuse) is not news.
    var gpuMemoryLabel: String {
        guard cacheBytes >= 1 << 30 else { return activeFormatted }
        return "\(activeFormatted) (+\(cacheFormatted) cache)"
    }

    /// Fraction (0...1) of `totalBytes` physical RAM occupied by the model's GPU
    /// (MLX) footprint. The bar's denominator is total RAM — NOT `peak×2`, which
    /// pinned the old bar at exactly 0.5 whenever `active == peak` (the steady
    /// state after load). Returns 0 for a non-positive total.
    func gpuFraction(ofTotal totalBytes: Int64) -> Double {
        Self.fraction(activeBytes, of: totalBytes)
    }

    /// Fraction (0...1) of `totalBytes` physical RAM currently available
    /// (reclaimable). Same denominator as `gpuFraction` so the two bars are
    /// directly comparable.
    func availableFraction(ofTotal totalBytes: Int64) -> Double {
        Self.fraction(availableBytes, of: totalBytes)
    }

    private static func fraction(_ part: Int64, of total: Int64) -> Double {
        guard total > 0 else { return 0 }
        return min(1.0, max(0.0, Double(part) / Double(total)))
    }

    /// Decode the `memory` object from the server's `/props` response. Pure and
    /// testable; `APIClient.fetchProps` calls this after pulling `json["memory"]`.
    static func parse(_ mem: [String: Any]) -> MemoryInfo {
        MemoryInfo(
            activeBytes: mem["active_bytes"] as? Int64 ?? 0,
            peakBytes: mem["peak_bytes"] as? Int64 ?? 0,
            availableBytes: mem["available_bytes"] as? Int64 ?? 0,
            maxSafeContext: mem["max_safe_context"] as? Int ?? 0,
            cacheBytes: mem["cache_bytes"] as? Int64 ?? 0,
            weightsBytes: mem["weights_bytes"] as? Int64 ?? 0,
            kvCacheBytes: mem["kv_cache_bytes"] as? Int64 ?? 0
        )
    }

    static func format(_ bytes: Int64) -> String {
        let gb = Double(bytes) / (1024 * 1024 * 1024)
        if gb >= 1 { return String(format: "%.1f GB", gb) }
        let mb = Double(bytes) / (1024 * 1024)
        return String(format: "%.0f MB", mb)
    }

    /// Format a `[min, max]` byte range as a single string with a shared unit
    /// (GB if `max ≥ 1 GB`, else MB). Used by `HFModel.ramEstimate` to surface
    /// a GGUF repo's smallest-to-largest quant size in one column slot
    /// (e.g. "1.7–8.5 GB") without blowing past the column's ~80px budget.
    /// The "–" is U+2013 (en dash) — same glyph as `MemoryInfo.format`'s
    /// existing strings stay narrow with.
    static func formatRange(_ minBytes: Int64, _ maxBytes: Int64) -> String {
        let lo = min(minBytes, maxBytes)
        let hi = max(minBytes, maxBytes)
        if lo == hi { return format(lo) }
        let gbDivisor = Double(1024 * 1024 * 1024)
        let mbDivisor = Double(1024 * 1024)
        if Double(hi) / gbDivisor >= 1.0 {
            return String(format: "%.1f\u{2013}%.1f GB", Double(lo) / gbDivisor, Double(hi) / gbDivisor)
        }
        return String(format: "%.0f\u{2013}%.0f MB", Double(lo) / mbDivisor, Double(hi) / mbDivisor)
    }
}

enum ServerStatus: Equatable {
    case stopped
    case starting
    case running
    case error(String)

    var label: String {
        switch self {
        case .stopped: "Stopped"
        case .starting: "Starting..."
        case .running: "Running"
        case .error(let msg): "Error: \(msg)"
        }
    }

    var color: String {
        switch self {
        case .stopped: "red"
        case .starting: "orange"
        case .running: "green"
        case .error: "red"
        }
    }
}

enum LocalModelSource: String, Codable, Hashable, CaseIterable {
    case mlxServe
    case lmStudio
    /// Discovered in the Hugging Face hub cache (`~/.cache/huggingface/hub`,
    /// where `huggingface_hub` / `mlx_lm` download). Read-only in the app — the
    /// cache's blob/ref/symlink structure is managed by `huggingface-cli`.
    case huggingFace
    /// The canonical model folder of ANOTHER local-inference tool, found by
    /// `ToolModelRoots.detected()` rather than configured by anyone.
    ///
    /// One case per tool, deliberately. A single shared "other tools" bucket
    /// tells you a folder exists but not whose it is, and the whole point of
    /// the read-only badge is to send you to the app that owns the file — a
    /// heading that cannot name that app cannot do it. LM Studio and the
    /// Hugging Face cache were already per-source for the same reason; adding
    /// a tool is one case here plus one path in `ToolModelRoots`.
    case mtplx
    case osaurus
    case custom

    /// Heading for this source's group in a model picker. `allCases` order is
    /// the order pickers render, so it also decides which group comes first.
    ///
    /// LM Studio held the generic "Other Discovered Models" back when it was
    /// the only folder MLX Core did not own. It no longer is, so the generic
    /// title moved to the generic bucket and LM Studio says its own name.
    var sectionTitle: String {
        switch self {
        case .mlxServe: "MLX-Serve Models"
        case .lmStudio: "LM Studio Models"
        case .huggingFace: "Hugging Face Cache"
        case .mtplx: "MTPLX Models"
        case .osaurus: "Osaurus Models"
        case .custom: "Custom Folder"
        }
    }
}

/// Distinguishes a base model from a paired drafter checkpoint. Drafters are
/// `gemma-4-*-it-assistant-bf16` directories whose `config.json` declares
/// `model_type: "gemma4_assistant"` — they aren't loadable as a target on
/// their own, so the Model Browser groups them separately and Settings hides
/// them from the model picker.
enum ModelKind: String, Codable, Hashable {
    case base
    case drafter
}

/// Which embedded engine serves a model. Mirrors the server's auto-routing:
/// safetensors dirs run on the native MLX path; `.gguf` files route to the
/// embedded llama.cpp engine.
enum ModelEngine: String, Hashable {
    case mlx
    case llamaCpp

    /// Compact tag for picker-row disambiguation.
    var shortLabel: String {
        switch self {
        case .mlx: "MLX-Serve"
        case .llamaCpp: "GGUF"
        }
    }

    /// Weight-format tag for metadata captions — the useful MLX-vs-GGUF
    /// distinction, without the "MLX-Serve" app-name noise (`shortLabel` keeps
    /// that for picker disambiguation).
    var formatLabel: String {
        switch self {
        case .mlx: "MLX"
        case .llamaCpp: "GGUF"
        }
    }

    /// Human-readable engine name for the status menu.
    var displayName: String {
        switch self {
        case .mlx: "MLX-Serve"
        case .llamaCpp: "GGUF · llama.cpp"
        }
    }
}

/// Why a directory that LOOKS like a model cannot be one.
///
/// Discovery used to answer this question by dropping the folder: no
/// `.safetensors`, no entry. That hid the folder from the only app willing to
/// tell you it was junk, while the server — which does not run this check —
/// registered it and would have died on the first load. Worse, the check was
/// file-EXISTS, so a directory whose entire weight payload is a 48 KB stub
/// passed it and was offered as a real, selectable model.
///
/// A defective folder is LISTED, never picked, and always deletable. It is the
/// one case where the read-only rule for other tools' trees does not apply:
/// nobody wants to keep a broken folder, and the app that owns it is not
/// showing it to you either.
enum ModelDefect: String, Codable, Hashable, CaseIterable {
    /// `config.json` present, but the weight bytes beside it could not be a
    /// checkpoint. Covers both "no `.safetensors` at all" and "a stub file".
    case missingWeights
    /// `model.safetensors.index.json` names shards that are not on disk. This
    /// one is EXACT — the checkpoint lists its own parts, so nothing is
    /// inferred from size.
    case missingShards
    /// A `.partial` / `.incomplete` file is still sitting in the directory.
    case interruptedDownload

    /// Short badge text for the row.
    var label: String {
        switch self {
        case .missingWeights: "No weights"
        case .missingShards: "Missing shards"
        case .interruptedDownload: "Interrupted"
        }
    }

    /// What it is and what to do about it. Shown on the row and in the delete
    /// confirmation — a row you are invited to delete has to justify itself.
    var explanation: String {
        switch self {
        case .missingWeights:
            return "This folder has a config but no usable model weights, so nothing can load it. It is safe to delete."
        case .missingShards:
            return "Some of this checkpoint\u{2019}s weight files are missing, so it cannot load. Re-download it or delete it."
        case .interruptedDownload:
            return "A download into this folder was interrupted and never finished. Re-download it or delete it."
        }
    }
}

struct LocalModel: Identifiable, Hashable {
    let id: String
    let name: String
    let path: String
    let sizeFormatted: String
    let modelType: String
    let source: LocalModelSource
    let kind: ModelKind
    // The fields below are read from `config.json` at discovery (the
    // authoritative source); they default to nil/false for GGUF and any model
    // whose config we didn't parse, in which case the accessors fall back to
    // name-derived hints where possible.
    /// `vision_config` present on a non-`_text` architecture.
    var hasVision: Bool = false
    /// Quantization bit-width from `config.json`'s `quantization.bits`.
    var quantBits: Int? = nil
    /// `max_position_embeddings`.
    var contextLength: Int? = nil
    /// Total MoE experts (`num_experts` / `num_local_experts` / `n_routed_experts`).
    var numExperts: Int? = nil
    /// Active MoE experts per token (`num_experts_per_tok`).
    var activeExperts: Int? = nil
    var supportsQwen4Prefill = false
    /// A pack Sushi's converter wrote (`DownloadManager.isSushiPack`), served by Sushi's engine.
    var isStq = false
    /// The dir ships an MTP head (`DownloadManager.dirHasMtpHead`).
    var hasMtpHead: Bool = false
    /// The `.gguf` basename this model IS, when it's one quant of a GGUF repo.
    /// A repo folder holds many quants and each is separately loadable, so
    /// discovery emits one `LocalModel` per file and `path` points at the file.
    /// nil for MLX checkpoints, whose `path` is the directory.
    var quantFile: String? = nil
    /// The quant's menu label as `GgufQuant.groupQuants` resolved it — which is
    /// the only place that can see the SIBLINGS, and so the only place that can
    /// tell two builds of one scheme apart. nil ⇒ derive it from the filename.
    var quantLabel: String? = nil

    /// The files' size on disk, which `sizeFormatted` prints.
    var sizeBytes: Int64 = 0

    /// Non-nil when this directory cannot serve as a model. See `ModelDefect`.
    /// A defective row is listed so you can see and remove it, and is excluded
    /// from every picker.
    var defect: ModelDefect? = nil
    /// The destination of a live transfer: listed, never picked.
    var isDownloading: Bool = false
    /// Its config declares a marker-claimed media type (`mediaTypeMarkers`) without the markers.
    var lacksMediaMarkers: Bool = false
    /// What the running server serves this pack as (its row's `modality`; nil for a language model). An outside
    /// plugin's decision pack names only the trunk it rides in config.json, so the scan alone reads it as chat.
    var servedModality: String? = nil
    /// Serves `/v1/embeddings` and no chat (`DownloadManager.servesEmbeddings`). Not set for `bert` and
    /// `embedding_gemma2`, which `isChatPickable` excludes by type instead.
    var servesEmbeddings: Bool = false

    /// A typed-decision pack: a built-in family by its type, or one the server serves as `decisions`.
    var isDecisionPack: Bool { isDecisionModelType(modelType) || servedModality == "decisions" }

    /// The type the media tables classify: empty for a pack that lacks its type's markers.
    var mediaModelType: String { lacksMediaMarkers ? "" : modelType }

    var isSupportedArchitecture: Bool {
        supportedModelTypes.contains(modelType) || isMediaModelType(mediaModelType)
            || OutsidePlugins.served.chat.contains(modelType) || OutsidePlugins.served.media.contains(modelType)
    }

    /// True only for models physically in `~/.mlx-serve/models` (source
    /// `.mlxServe`) — the one tree the app owns and may delete. LM Studio's
    /// folder, the Hugging Face hub cache, and a user-added custom folder are
    /// all owned by another tool or the user; the app loads them but must never
    /// delete into them (deleting an HF snapshot orphans shared blobs and
    /// dangles `refs/main`; the others simply aren't ours to remove).
    var isDeletable: Bool {
        // Junk in a foreign tree is still junk. The read-only rule exists so we
        // never remove another app's WORKING model; a folder that cannot load
        // is not one, and the owning app is not offering to clean it up either.
        if defect != nil { return true }
        return source == .mlxServe
    }

    /// Non-nil when this model is read-only (not `isDeletable`): the user-facing
    /// reason shown on the badge that replaces the trash. nil for `.mlxServe`.
    var externalReadOnlyReason: String? {
        // A deletable row must not also claim to be read-only — the badge and
        // the trash are the same slot, and `isDeletable` already said trash.
        if defect != nil { return nil }
        switch source {
        case .mlxServe: return nil
        case .lmStudio: return "In LM Studio\u{2019}s models folder \u{2014} manage it in LM Studio. MLX-Serve loads it read-only."
        case .huggingFace: return "In the Hugging Face cache \u{2014} manage with huggingface-cli. MLX-Serve loads it read-only."
        case .mtplx: return "In MTPLX\u{2019}s models folder \u{2014} manage it in MTPLX. MLX-Serve loads it read-only."
        case .osaurus: return "In Osaurus\u{2019}s models folder \u{2014} manage it in Osaurus. MLX-Serve loads it read-only."
        case .custom: return "In a custom models folder you added \u{2014} MLX-Serve loads it read-only and won\u{2019}t delete it."
        }
    }

    /// Offerable by chat-model pickers (tray menu, task sheet, auto-select):
    /// a base checkpoint whose architecture serves chat completions. Excludes
    /// drafters, media models (LTX "AudioVideo", FLUX/Krea, Qwen3-TTS,
    /// Hunyuan3D, AceStep), image classifiers ("vit"), and
    /// embeddings-only "bert" and "embedding_gemma2" encoders — those live under ~/.mlx-serve/models
    /// as gen-pane / doc-RAG dependencies and load by path, never as the
    /// tray's primary model. The Model Browser's Downloaded tab still lists
    /// them (size + delete) and, since they ARE supported architectures,
    /// no longer flags them "Unsupported".
    /// True when the folder is complete on disk and not currently downloading.
    var isUsable: Bool { defect == nil && !isDownloading }

    var isChatPickable: Bool {
        guard isUsable else { return false }
        return kind == .base && isSupportedArchitecture && modelType != "bert" && modelType != "embedding_gemma2" && modelType != "qwen3_asr" && modelType != "qwen3_forced_aligner" && !isMediaModelType(modelType)
            && !OutsidePlugins.served.media.contains(modelType) && servedModality == nil && !servesEmbeddings
    }

    /// `models` with what the server serves each one as, from its rows.
    static func withServedModalities(_ models: [LocalModel], rows: [ModelInfo]) -> [LocalModel] {
        models.map { m in
            var m = m
            m.servedModality = ModelSettingsApply.row(for: m.path, in: rows)?.modality
            return m
        }
    }

    /// Likely tool/function-calling support (name heuristic, shared with the
    /// search rows via `HFModel.likelyToolCalling`).
    var hasToolCalling: Bool {
        HFModel.likelyToolCalling(forName: name)
    }

    /// Quantization label. Prefers `config.json`'s `bits` (authoritative);
    /// falls back to the name parser for GGUF / configs without a quant block.
    var quantization: String? {
        if let b = quantBits { return "\(b)-bit" }
        return HFModel.quantizationLabel(forId: name)
    }

    /// Headline parameter count parsed from the name (e.g. "32B", "30B"). This
    /// is the one figure NOT in config.json — it's marketing-rounded in the name
    /// and only exactly recoverable by summing tensor shapes. nil when absent.
    var paramSize: String? {
        HFModel.paramSizeLabel(forName: name)
    }

    /// "8/128 experts" (active/total) when this is an MoE config, else nil.
    var expertSummary: String? {
        guard let total = numExperts, let active = activeExperts else { return nil }
        return "\(active)/\(total) experts"
    }

    /// Context window as a compact label, e.g. 262144 → "256K ctx", 1048576 →
    /// "1M ctx". nil when unknown.
    var contextSummary: String? {
        guard let n = contextLength else { return nil }
        return Self.formatContext(n)
    }

    static func formatContext(_ n: Int) -> String {
        if n >= 1024 * 1024, n % (1024 * 1024) == 0 { return "\(n / (1024 * 1024))M ctx" }
        if n >= 1024 { return "\(n / 1024)K ctx" }
        return "\(n) ctx"
    }

    /// One-line metadata caption for the Downloaded tab, e.g.
    /// "30B · 8-bit · 8/128 experts · 256K ctx · qwen3_moe · MLX". Everything
    /// except the headline param count is config-sourced; tokens the model
    /// doesn't have are omitted. Capabilities (vision / tools) render as icons
    /// in the row, not here.
    var metadataSummary: String {
        var tokens: [String] = []
        if let p = paramSize { tokens.append(p) }
        if let q = quantization { tokens.append(q) }
        if let e = expertSummary { tokens.append(e) }
        if let c = contextSummary { tokens.append(c) }
        tokens.append(modelType)
        tokens.append(engine.formatLabel)
        return tokens.joined(separator: " · ")
    }

    /// Defaults to `.mlx` (MLX-Serve) whenever the engine can't be
    /// positively determined — only a `.gguf` path routes elsewhere.
    var engine: ModelEngine {
        path.lowercased().hasSuffix(".gguf") ? .llamaCpp : .mlx
    }

    /// What every picker and list row shows. For a GGUF quant that's the repo
    /// name plus the quant it is (`unsloth/Qwen3.5-4B-GGUF · Q4_K_M`) — sibling
    /// quants share a `name`, so the name alone can't tell them apart, and
    /// `name` has to stay the repo name because filters and grouping key off it.
    var displayLabel: String {
        guard let quantFile else { return name }
        return "\(name) · \(quantLabel ?? DownloadManager.quantLabel(forFilename: quantFile))"
    }

    /// Display labels shared by more than one model. macOS `.menu` Pickers key
    /// the checkmark state by item TITLE, so two same-titled rows (one GGUF,
    /// one MLX) both render selected — rows whose label is in this set need an
    /// engine suffix to keep titles unique. Computed on `displayLabel`, not
    /// `name`: two quants of one repo share a name but are already distinct
    /// here, and tagging them both "· GGUF" would leave them identical.
    static func duplicateNames(in models: [LocalModel]) -> Set<String> {
        var seen = Set<String>()
        var dups = Set<String>()
        for m in models {
            if !seen.insert(m.displayLabel).inserted {
                dups.insert(m.displayLabel)
            }
        }
        return dups
    }
}

/// Gemma 4 size designators that have a published assistant drafter today.
/// Naming intentionally matches the segment in `gemma-4-{E2B,...}-it-...`.
enum GemmaVariant: String, CaseIterable, Hashable {
    case E2B
    case E4B
    case gemma12B = "12B"
    case gemma31B = "31B"
    case moe26B = "26B-A4B"

    /// Full HF repo path of the assistant drafter. All variants use the
    /// `mlx-community/...-it-assistant-bf16` uniform path. bf16 is the only
    /// quant mlx-community publishes for the older variants (E2B/E4B/26B-A4B/
    /// 31B as of 2026-06 — HF 401s on the 8bit suffix for those), so we keep
    /// the new 12B unified drafter on the same suffix even though an 8bit
    /// build exists. Adding a new variant? Verify with
    /// `curl -sI https://huggingface.co/api/models/<repo>` first.
    var drafterRepoId: String {
        "mlx-community/gemma-4-\(rawValue)-it-assistant-bf16"
    }

    /// Safetensors size of the drafter repo (HF listing, 2026-09).
    var drafterSizeGB: Double {
        switch self {
        case .E2B, .E4B: 0.16
        case .gemma12B: 0.85
        case .moe26B: 0.84
        case .gemma31B: 0.94
        }
    }

    /// Last path component of the drafter repo — also the on-disk dir name
    /// the discoverer matches against.
    var drafterDirName: String {
        (drafterRepoId as NSString).lastPathComponent
    }

    /// Human-readable target label for the pairing banner ("for E4B").
    var label: String { rawValue }
}

struct LocalDrafter: Hashable {
    let url: URL
    let variant: GemmaVariant
}

struct GemmaModelOption: Identifiable {
    let id: String
    let displayName: String
    let repoId: String
    let sizeEstimate: String
    /// Optional explicit GGUF filename within `repoId`. When non-nil the
    /// downloader resolves a single `.gguf` artifact and the server loads it
    /// through the embedded llama.cpp engine instead of the MLX/safetensors path.
    let ggufFilename: String?

    init(id: String, displayName: String, repoId: String, sizeEstimate: String, ggufFilename: String? = nil) {
        self.id = id
        self.displayName = displayName
        self.repoId = repoId
        self.sizeEstimate = sizeEstimate
        self.ggufFilename = ggufFilename
    }
}

let gemmaModelOptions: [GemmaModelOption] = [
    // E2B: 5.1B params, 2.3B active — fits 8 GB+ Macs
    GemmaModelOption(id: "e2b-4bit", displayName: "Gemma 4 E2B (4-bit)", repoId: "mlx-community/gemma-4-e2b-it-4bit", sizeEstimate: "~3.4 GB"),
    GemmaModelOption(id: "e2b-8bit", displayName: "Gemma 4 E2B (8-bit)", repoId: "mlx-community/gemma-4-e2b-it-8bit", sizeEstimate: "~5.5 GB"),
    // E4B: 8B params, 4.5B active — fits 16 GB+ Macs
    GemmaModelOption(id: "e4b-4bit", displayName: "Gemma 4 E4B (4-bit)", repoId: "mlx-community/gemma-4-e4b-it-4bit", sizeEstimate: "~5.2 GB"),
    GemmaModelOption(id: "e4b-8bit", displayName: "Gemma 4 E4B (8-bit)", repoId: "mlx-community/gemma-4-e4b-it-8bit", sizeEstimate: "~8.5 GB"),
    // 12B: dense — fits 16 GB+ Macs (4-bit) or 24 GB+ (8-bit).
    GemmaModelOption(id: "12b-4bit", displayName: "Gemma 4 12B (4-bit)", repoId: "mlx-community/gemma-4-12b-it-4bit", sizeEstimate: "~7.1 GB, needs 16 GB+ RAM"),
    GemmaModelOption(id: "12b-8bit", displayName: "Gemma 4 12B (8-bit)", repoId: "mlx-community/gemma-4-12b-it-8bit", sizeEstimate: "~12.8 GB, needs 24 GB+ RAM"),
    // Gemma 3 12B (4-bit) — a capable chat model in its own right, AND the text
    // encoder LTX-Video uses. Downloading the LTX bundle pulls this; it also
    // shows here so it can be picked as a standalone chat model.
    GemmaModelOption(id: "gemma3-12b-4bit", displayName: "Gemma 3 12B (4-bit)", repoId: "mlx-community/gemma-3-12b-it-4bit", sizeEstimate: "~7.1 GB, needs 16 GB+ RAM — also the LTX-Video text encoder"),
    // 26B-A4B: 25.2B MoE, only 3.8B active per token — fits 24 GB+ Macs (4-bit) or 36 GB+ (8-bit)
    GemmaModelOption(id: "26b-a4b-4bit", displayName: "Gemma 4 26B-A4B (4-bit)", repoId: "mlx-community/gemma-4-26b-a4b-it-4bit", sizeEstimate: "~15.6 GB, needs 24 GB+ RAM"),
    GemmaModelOption(id: "26b-a4b-8bit", displayName: "Gemma 4 26B-A4B (8-bit)", repoId: "mlx-community/gemma-4-26b-a4b-it-8bit", sizeEstimate: "~28 GB, needs 36 GB+ RAM"),
    // 31B: 31B dense — fits 36 GB+ Macs (4-bit) or 48 GB+ (8-bit)
    GemmaModelOption(id: "31b-4bit", displayName: "Gemma 4 31B (4-bit)", repoId: "mlx-community/gemma-4-31b-it-4bit", sizeEstimate: "~18.4 GB, needs 36 GB+ RAM"),
    GemmaModelOption(id: "31b-8bit", displayName: "Gemma 4 31B (8-bit)", repoId: "mlx-community/gemma-4-31b-it-8bit", sizeEstimate: "~33.8 GB, needs 48 GB+ RAM"),
    // Qwen 3.8 27B dense (4-bit), vision + a native MTP head IN the checkpoint —
    // fits 24 GB+ Macs. The server auto-loads the head for multi-token
    // speculative decode (26 -> 75 tok/s on code, M4 Max). Supersedes the
    // Qwen 3.6 27B MTP entry: same geometry, newer weights, images too.
    GemmaModelOption(id: "qwen38-27b-4bit", displayName: "Qwen 3.8 27B (4-bit, MTP)", repoId: "ddalcu/Qwen3.8-27B-MLX-Serve-4bit", sizeEstimate: "~18.2 GB, needs 24 GB+ RAM"),
]

/// Subset of `gemmaModelOptions` surfaced in the menu-bar Download Models
/// popover. 4-bit quants are the default tray choice — they fit the widest
/// range of Macs (the 4-bit 31B is ~18 GB vs 33 GB at 8-bit) so most users
/// can install something useful without bouncing into the full Model Browser.
/// Excludes Gemma 3/4 12B and E2B since they're available in the model browser.
let gemmaModelOptionsTrayMenu = gemmaModelOptions.filter {
    !$0.id.contains("12b") && !$0.id.contains("e2b") && $0.id.contains("4bit")
}
