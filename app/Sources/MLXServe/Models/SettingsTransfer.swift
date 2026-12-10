import Foundation

/// The file Export/Import Settings move: `ServerOptions` + `generation-settings.json`, what Reset All resets.
/// Credentials never leave this Mac; an import keeps this Mac's Telegram block and voice clip.
enum SettingsTransfer {
    static let format = "mlx-serve-settings"
    static let version = 1

    private struct File: Codable {
        var format: String
        var version: Int
        var settings: ServerOptions
        var generationDefaults: GenerationDefaults?
    }

    private struct Header: Decodable {
        var format: String?
        var version: Int?
    }

    enum ImportError: LocalizedError, Equatable {
        case unreadable
        case notSettingsFile
        case newerVersion(Int)

        var errorDescription: String? {
            switch self {
            case .unreadable:
                return L10n.text("The file is damaged or holds a value Settings cannot use.")
            case .notSettingsFile:
                return L10n.text("This is not an MLX Serve settings file.")
            case .newerVersion:
                return L10n.text("A newer MLX Serve wrote this file. Update the app, then import it again.")
            }
        }
    }

    static func export(_ options: ServerOptions, generationDefaults: GenerationDefaults) throws -> Data {
        var clean = options
        clean.apiKey = ""
        clean.telegram.botToken = ""
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(File(format: format, version: version,
                                       settings: clean, generationDefaults: generationDefaults))
    }

    /// Nil `generationDefaults` = the file has none, so the Request Defaults stay as they are.
    static func read(_ data: Data, keeping current: ServerOptions) throws
        -> (options: ServerOptions, generationDefaults: GenerationDefaults?) {
        let decoder = JSONDecoder()
        guard let header = try? decoder.decode(Header.self, from: data) else { throw ImportError.unreadable }
        guard header.format == format, let fileVersion = header.version else { throw ImportError.notSettingsFile }
        guard fileVersion <= version else { throw ImportError.newerVersion(fileVersion) }
        guard let file = try? decoder.decode(File.self, from: data) else { throw ImportError.unreadable }
        var options = file.settings.clampedToBounds(keepingPort: current.port)
        options.apiKey = current.apiKey
        options.telegram = current.telegram
        options.voiceClonePath = current.voiceClonePath
        options.voiceCloneLabel = current.voiceCloneLabel
        return (options, file.generationDefaults)
    }
}

extension ServerOptions {
    /// The ranges the Settings steppers allow. An imported file is held to
    /// them too, so it cannot set a count the screen could never reach.
    enum Bounds {
        static let pldDraftLen = 1...16
        static let pldKeyLen = 1...8
        static let maxConcurrent = 1...8
        static let maxResidentModels = 1...8
        static let prefixCacheEntries = 1...16
        static let aneSlots = 1...4
        static let tokenizeCacheEntries = 0...32
        static let llamaCacheEntries = 1...8
        static let llamaMtpDrafts = 0...8
    }

    /// Every stepper count clamped into `Bounds`; port 0 (nothing can listen
    /// there) becomes `keepingPort`.
    func clampedToBounds(keepingPort: UInt16) -> ServerOptions {
        func clamp(_ v: Int, _ r: ClosedRange<Int>) -> Int { min(max(v, r.lowerBound), r.upperBound) }
        var o = self
        if o.port == 0 { o.port = keepingPort }
        o.pldDraftLen = clamp(o.pldDraftLen, Bounds.pldDraftLen)
        o.pldKeyLen = clamp(o.pldKeyLen, Bounds.pldKeyLen)
        o.maxConcurrent = clamp(o.maxConcurrent, Bounds.maxConcurrent)
        o.maxResidentModels = clamp(o.maxResidentModels, Bounds.maxResidentModels)
        o.prefixCacheEntries = clamp(o.prefixCacheEntries, Bounds.prefixCacheEntries)
        o.aneSlots = clamp(o.aneSlots, Bounds.aneSlots)
        o.tokenizeCacheEntries = clamp(o.tokenizeCacheEntries, Bounds.tokenizeCacheEntries)
        o.llamaCacheEntries = clamp(o.llamaCacheEntries, Bounds.llamaCacheEntries)
        o.llamaMtpDrafts = clamp(o.llamaMtpDrafts, Bounds.llamaMtpDrafts)
        return o
    }
}
