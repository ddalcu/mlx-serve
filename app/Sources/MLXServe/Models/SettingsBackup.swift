import Foundation

struct SettingsBackup: Codable {
    private let format: String
    private let version: Int
    private let options: [String: JSONValue]
    private let generation: GenerationDefaults
    private let interface: Interface

    enum Failure: LocalizedError {
        case invalid, version

        var errorDescription: String? {
            switch self {
            case .invalid: return L10n.text("This file is not a valid MLX-Serve settings backup.")
            case .version: return L10n.text("This version of the settings backup is not supported.")
            }
        }
    }

    static func export(_ options: ServerOptions, generation: GenerationDefaults,
                       defaults: UserDefaults = .standard) throws -> Data {
        let backup = try Self(format: "mlx-serve-settings", version: 1, options: portableValues(options),
                              generation: generation, interface: Interface(defaults))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(backup)
        _ = try read(data)
        return data
    }

    static func read(_ data: Data) throws -> Self {
        struct Header: Decodable {
            let format: String
            let version: Int
        }
        let decoder = JSONDecoder()
        guard let header = try? decoder.decode(Header.self, from: data),
              header.format == "mlx-serve-settings" else { throw Failure.invalid }
        guard header.version == 1 else { throw Failure.version }
        guard let backup = try? decoder.decode(Self.self, from: data) else { throw Failure.invalid }
        let incoming = backup.portableOptions
        // Reject stale enum values and cache counts that local migration would silently correct.
        guard let decoded = try? decodeOptions(incoming),
              decoded.validBackupRanges,
              let canonical = try? portableValues(decoded),
              incoming.allSatisfy({ canonical[$0.key] == $0.value }) else { throw Failure.invalid }
        return backup
    }

    func apply(to current: ServerOptions, defaults: UserDefaults = .standard,
               path: String = GenerationDefaultsFile.defaultPath) throws -> ServerOptions {
        let merged = try Self.values(current).merging(portableOptions) { _, incoming in incoming }
        let result = try Self.decodeOptions(merged)
        // Write the file atomically before changing preferences so a failed write leaves them intact.
        try GenerationDefaultsFile.save(generation, path: path)
        interface.apply(to: defaults)
        return result
    }

    private static let portableKeys: Set<String> = [
        "noVision", "toolAutocorrect", "quitKeepsRunning", "restartOnCrash",
        "notifyCreations", "notifyDownloads",
        "enablePLD", "enableMTP", "enableDSpark", "anePrefill", "aneImage", "aneVideo", "aneAudio",
        "w8a8", "batchedDecode", "hotPrefixCacheEnabled", "enableSplash", "mlxGguf", "voiceSilenceTimeout", "thinkingSound",
        "ctxSize", "pldDraftLen", "pldKeyLen", "mtpDepth", "aneSlots", "maxConcurrent",
        "prefixCacheEntries", "maxResidentModels", "idleEvictSecs", "llamaCacheEntries",
        "llamaMtpDrafts", "llamaUbatch", "tokenizeCacheEntries", "prefillChunk",
        "decodeAttnQuantChoice", "kvQuant", "llamaKvQuant", "pleGather", "voiceEngine", "transcribeEngine",
    ]

    private var portableOptions: [String: JSONValue] {
        options.filter { Self.portableKeys.contains($0.key) }
    }

    private static func values(_ options: ServerOptions) throws -> [String: JSONValue] {
        try JSONDecoder().decode([String: JSONValue].self, from: JSONEncoder().encode(options))
    }

    private static func portableValues(_ options: ServerOptions) throws -> [String: JSONValue] {
        let all = try values(options)
        // Missing keys keep local values. Only an explicit null resets an optional setting to automatic.
        return Dictionary(uniqueKeysWithValues: portableKeys.map { ($0, all[$0] ?? .null) })
    }

    private static func decodeOptions(_ values: [String: JSONValue]) throws -> ServerOptions {
        try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(values))
    }

    private struct Interface: Codable {
        let appearanceMode: AppAppearanceMode?
        let accentColor: AppAccentColor?
        let textSize: ChatTextSize?
        let interfaceTextSize: InterfaceTextSize?
        let chatColumn: ChatColumnWidth?
        let audioPlayerStyle: AudioPlayerStyle?
        let compactMode: Bool?
        let sidebarShow3D: Bool?

        init(_ defaults: UserDefaults) {
            appearanceMode = AppAppearanceMode(rawValue: defaults.string(forKey: InterfacePrefKey.appearanceMode) ?? "") ?? .system
            accentColor = AppAccentColor(rawValue: defaults.string(forKey: InterfacePrefKey.accentColor) ?? "") ?? .system
            textSize = ChatTextSize(rawValue: defaults.string(forKey: InterfacePrefKey.textSize) ?? "") ?? .medium
            interfaceTextSize = InterfaceTextSize(rawValue: defaults.string(forKey: InterfacePrefKey.interfaceTextSize) ?? "") ?? .medium
            chatColumn = ChatColumnWidth(rawValue: defaults.string(forKey: InterfacePrefKey.chatColumn) ?? "") ?? .wide
            audioPlayerStyle = AudioPlayerStyle(rawValue: defaults.string(forKey: InterfacePrefKey.audioPlayerStyle) ?? "") ?? .defaultStyle
            compactMode = defaults.bool(forKey: InterfacePrefKey.compactMode)
            sidebarShow3D = defaults.bool(forKey: InterfacePrefKey.sidebarShow3D)
        }

        func apply(to defaults: UserDefaults) {
            if let appearanceMode { defaults.set(appearanceMode.rawValue, forKey: InterfacePrefKey.appearanceMode) }
            if let accentColor { defaults.set(accentColor.rawValue, forKey: InterfacePrefKey.accentColor) }
            if let textSize { defaults.set(textSize.rawValue, forKey: InterfacePrefKey.textSize) }
            if let interfaceTextSize {
                if defaults === UserDefaults.standard { InterfaceTextScale.shared.size = interfaceTextSize }
                else { defaults.set(interfaceTextSize.rawValue, forKey: InterfacePrefKey.interfaceTextSize) }
            }
            if let chatColumn { defaults.set(chatColumn.rawValue, forKey: InterfacePrefKey.chatColumn) }
            if let audioPlayerStyle { defaults.set(audioPlayerStyle.rawValue, forKey: InterfacePrefKey.audioPlayerStyle) }
            if let compactMode { defaults.set(compactMode, forKey: InterfacePrefKey.compactMode) }
            if let sidebarShow3D { defaults.set(sidebarShow3D, forKey: InterfacePrefKey.sidebarShow3D) }
        }
    }
}

private extension ServerOptions {
    var validBackupRanges: Bool {
        // Older settings may use context lengths and idle timeouts outside the slider presets.
        let nonnegativeInt32 = 0...Int(Int32.max)
        return nonnegativeInt32.contains(ctxSize) && nonnegativeInt32.contains(idleEvictSecs) &&
            Self.pldDraftLenRange.contains(pldDraftLen) && Self.pldKeyLenRange.contains(pldKeyLen) &&
            (mtpDepth == 0 || Self.mtpDepthRange.contains(mtpDepth)) && Self.aneSlotsRange.contains(aneSlots) &&
            Self.concurrentRequestRange.contains(maxConcurrent) && Self.prefixEntryRange.contains(prefixCacheEntries) &&
            Self.maxResidentModelsRange.contains(maxResidentModels) && Self.tokenizeCacheEntriesRange.contains(tokenizeCacheEntries) &&
            Self.llamaCacheEntriesRange.contains(llamaCacheEntries) && Self.llamaMtpDraftsRange.contains(llamaMtpDrafts) &&
            (llamaUbatch == 0 || Self.llamaUbatchPresets.contains(llamaUbatch)) &&
            (prefillChunk == 0 || Self.prefillChunkPresets.contains(prefillChunk))
    }
}
