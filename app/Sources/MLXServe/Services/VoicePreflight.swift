import Foundation

/// Pure voice prerequisite checks and actionable notices; the recognizer supplies its live status through
/// `preflight()`.
enum VoicePreflight {
    /// A point-in-time read of the two things voice mode needs.
    struct Snapshot: Equatable {
        var micAuthorized: Bool
        /// The selected pack is ready, or the chat model takes the recording directly.
        var asrReady: Bool
        var engine: ServerOptions.TranscribeEngine = .combo
    }

    /// The single missing prerequisite to tell the user about: the mic first, then the speech model.
    enum Issue: Equatable {
        case microphoneDenied
        case asrMissing
        case nemotronMissing
    }

    /// A chat model that hears the recording needs no transcription pack.
    static func asrReady(wantsWords: Bool, onDisk: Bool) -> Bool { !wantsWords || onDisk }

    static func missingASR(for engine: ServerOptions.TranscribeEngine) -> Issue {
        switch engine {
        case .combo: return .asrMissing
        case .nemotron: return .nemotronMissing
        }
    }

    static func firstIssue(_ s: Snapshot) -> Issue? {
        if !s.micAuthorized { return .microphoneDenied }
        if !s.asrReady { return missingASR(for: s.engine) }
        return nil
    }

    /// One-line status for the voice panel's status row.
    static func shortMessage(for issue: Issue) -> String {
        switch issue {
        case .microphoneDenied: return "Microphone access is off"
        case .asrMissing:       return "Voice needs its speech model"
        case .nemotronMissing:  return "Needs Nemotron 3.5 Transcribe"
        }
    }

    /// Full, actionable explanation for the notice card.
    static func detail(for issue: Issue) -> String {
        switch issue {
        case .microphoneDenied:
            return L10n.text("Voice mode can't hear you — Microphone access is off for MLX-Serve. " +
                "Turn it on in System Settings → Privacy & Security → Microphone, then enable Voice again.")
        case .asrMissing:
            return L10n.text("Voice mode turns what you say into words on this Mac with Qwen3-ASR (about 1 GB). " +
                "Download it, then enable Voice again.")
        case .nemotronMissing:
            return L10n.text("Nemotron 3.5 Transcribe is unavailable on this Mac. Install the converted model or choose another transcription model in Settings → Voice & Transcribe.")
        }
    }

    /// Only microphone permission needs a link to System Settings.
    static func settingsURLString(for issue: Issue) -> String? {
        switch issue {
        case .microphoneDenied: return "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        case .asrMissing, .nemotronMissing: return nil
        }
    }

    static func actionLabel(for issue: Issue) -> String {
        switch issue {
        case .microphoneDenied: return "Open Privacy Settings"
        case .asrMissing:       return "Download Qwen3-ASR"
        case .nemotronMissing:  return "Change in Settings…"
        }
    }
}
