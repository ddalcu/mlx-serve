import Foundation

/// What a speech model can be asked for: its `/v1/models` row's answer, else what the app knows of its family.
struct SpeechChoices: Equatable {
    var voices: [String] = []
    var languages: [String] = []
    var clones: Bool
    /// The voice to name when none is picked; nil when the model picks its own.
    private(set) var requiredVoice: String?

    /// `lanModel` is the routing id of another Mac's model.
    init(_ model: AudioModelPreset, lanModel: String?, rows: [ModelInfo]) {
        clones = model.supportsCloning
        if model.backend == .kokoro { voices = AudioModelPreset.kokoroVoices }
        let row = rows.first {
            if let lanModel { return $0.name == lanModel }
            return $0.lanPeer == nil && $0.name == model.repo
        }
        guard let row, let reported = row.clonesVoice else { return }
        clones = reported
        voices = row.namedVoices
        requiredVoice = row.requiredVoice
        languages = row.languages
    }

    /// The voice to send for the one picked before.
    func voice(_ picked: String?) -> String? {
        if let picked, voices.contains(picked) { return picked }
        return requiredVoice
    }

    func language(_ picked: String?) -> String? {
        picked.flatMap { languages.contains($0) ? $0 : nil }
    }

    /// `uncle_fu` → "Uncle Fu".
    static func voiceName(_ id: String) -> String {
        id.split(separator: "_").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: " ")
    }

    /// A row names a language by its code (`ko`) or its English name (`korean`).
    static func languageName(_ id: String, locale: Locale = .current) -> String {
        locale.localizedString(forLanguageCode: codes[id.lowercased()] ?? id) ?? id.capitalized
    }

    /// Language codes by lowercased English name.
    private static let codes: [String: String] = {
        let english = Locale(identifier: "en")
        return Dictionary(Locale.LanguageCode.isoLanguageCodes.compactMap { code in
            english.localizedString(forLanguageCode: code.identifier).map { ($0.lowercased(), code.identifier) }
        }, uniquingKeysWith: { first, _ in first })
    }()
}

extension ModelInfo {
    /// `default` is the server's spelling of no pick, which the menus offer themselves.
    var namedVoices: [String] { voices.filter { $0 != "default" } }

    /// A Qwen3-TTS pack lists voices only when it refuses a request without one (CustomVoice).
    var requiredVoice: String? { architecture == "qwen3_tts" ? namedVoices.first : nil }
}
