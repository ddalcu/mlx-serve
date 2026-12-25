import Foundation

struct SettingsBackup: Codable {
    private let format: String
    private let version: Int
    private let options: Options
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
        let backup = Self(format: "mlx-serve-settings", version: 1, options: Options(options),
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
        guard let backup = try? decoder.decode(Self.self, from: data),
              backup.options.valid else { throw Failure.invalid }
        return backup
    }

    func apply(to current: ServerOptions, defaults: UserDefaults = .standard,
               path: String = GenerationDefaultsFile.defaultPath) throws -> ServerOptions {
        // 先原子写入可能失败的文件，再更新偏好，避免只恢复一部分。
        try GenerationDefaultsFile.save(generation, path: path)
        interface.apply(to: defaults)
        var result = current
        options.apply(to: &result)
        return result
    }

    // 双向白名单，新增的本机权限、凭据和路径不会自动进入备份。
    private struct Options: Codable {
        let noVision: Bool
        let toolAutocorrect: Bool
        let quitKeepsRunning: Bool
        let restartOnCrash: Bool
        let enablePLD: Bool
        let enableMTP: Bool
        let enableDSpark: Bool
        let anePrefill: Bool
        let aneImage: Bool
        let aneVideo: Bool
        let aneAudio: Bool
        let w8a8: Bool
        let batchedDecode: Bool
        let hotPrefixCacheEnabled: Bool
        let mlxGguf: Bool
        let thinkingSound: Bool
        let ctxSize: Int
        let pldDraftLen: Int
        let pldKeyLen: Int
        let mtpDepth: Int
        let aneSlots: Int
        let maxConcurrent: Int
        let prefixCacheEntries: Int
        let maxResidentModels: Int
        let idleEvictSecs: Int
        let llamaCacheEntries: Int
        let llamaMtpDrafts: Int
        let llamaUbatch: Int
        let tokenizeCacheEntries: Int
        let prefillChunk: Int
        let decodeAttnQuantChoice: Bool?
        let kvQuant: ServerOptions.KVQuant
        let llamaKvQuant: ServerOptions.LlamaKVQuant
        let pleGather: PleGather
        let voiceEngine: VoiceEngine
        let transcribeEngine: ServerOptions.TranscribeEngine

        init(_ source: ServerOptions) {
            noVision = source.noVision
            toolAutocorrect = source.toolAutocorrect
            quitKeepsRunning = source.quitKeepsRunning
            restartOnCrash = source.restartOnCrash
            enablePLD = source.enablePLD
            enableMTP = source.enableMTP
            enableDSpark = source.enableDSpark
            anePrefill = source.anePrefill
            aneImage = source.aneImage
            aneVideo = source.aneVideo
            aneAudio = source.aneAudio
            w8a8 = source.w8a8
            batchedDecode = source.batchedDecode
            hotPrefixCacheEnabled = source.hotPrefixCacheEnabled
            mlxGguf = source.mlxGguf
            thinkingSound = source.thinkingSound
            ctxSize = source.ctxSize
            pldDraftLen = source.pldDraftLen
            pldKeyLen = source.pldKeyLen
            mtpDepth = source.mtpDepth
            aneSlots = source.aneSlots
            maxConcurrent = source.maxConcurrent
            prefixCacheEntries = source.prefixCacheEntries
            maxResidentModels = source.maxResidentModels
            idleEvictSecs = source.idleEvictSecs
            llamaCacheEntries = source.llamaCacheEntries
            llamaMtpDrafts = source.llamaMtpDrafts
            llamaUbatch = source.llamaUbatch
            tokenizeCacheEntries = source.tokenizeCacheEntries
            prefillChunk = source.prefillChunk
            decodeAttnQuantChoice = source.decodeAttnQuantChoice
            kvQuant = source.kvQuant
            llamaKvQuant = source.llamaKvQuant
            pleGather = source.pleGather
            voiceEngine = source.voiceEngine
            transcribeEngine = source.transcribeEngine
        }

        func apply(to target: inout ServerOptions) {
            target.noVision = noVision
            target.toolAutocorrect = toolAutocorrect
            target.quitKeepsRunning = quitKeepsRunning
            target.restartOnCrash = restartOnCrash
            target.enablePLD = enablePLD
            target.enableMTP = enableMTP
            target.enableDSpark = enableDSpark
            target.anePrefill = anePrefill
            target.aneImage = aneImage
            target.aneVideo = aneVideo
            target.aneAudio = aneAudio
            target.w8a8 = w8a8
            target.batchedDecode = batchedDecode
            target.hotPrefixCacheEnabled = hotPrefixCacheEnabled
            target.mlxGguf = mlxGguf
            target.thinkingSound = thinkingSound
            target.ctxSize = ctxSize
            target.pldDraftLen = pldDraftLen
            target.pldKeyLen = pldKeyLen
            target.mtpDepth = mtpDepth
            target.aneSlots = aneSlots
            target.maxConcurrent = maxConcurrent
            target.prefixCacheEntries = prefixCacheEntries
            target.maxResidentModels = maxResidentModels
            target.idleEvictSecs = idleEvictSecs
            target.llamaCacheEntries = llamaCacheEntries
            target.llamaMtpDrafts = llamaMtpDrafts
            target.llamaUbatch = llamaUbatch
            target.tokenizeCacheEntries = tokenizeCacheEntries
            target.prefillChunk = prefillChunk
            target.decodeAttnQuantChoice = decodeAttnQuantChoice
            target.kvQuant = kvQuant
            target.llamaKvQuant = llamaKvQuant
            target.pleGather = pleGather
            target.voiceEngine = voiceEngine
            target.transcribeEngine = transcribeEngine
        }

        var valid: Bool {
            (0...Int(Int32.max)).contains(ctxSize) &&
            (1...16).contains(pldDraftLen) && (1...8).contains(pldKeyLen) &&
            (0...6).contains(mtpDepth) && (1...4).contains(aneSlots) &&
            ServerOptions.concurrentRequestRange.contains(maxConcurrent) &&
            ServerOptions.prefixEntryRange.contains(prefixCacheEntries) &&
            (1...8).contains(maxResidentModels) && (0...Int(Int32.max)).contains(idleEvictSecs) &&
            (1...8).contains(llamaCacheEntries) && (0...8).contains(llamaMtpDrafts) &&
            [0, 1024, 2048, 4096].contains(llamaUbatch) && (0...32).contains(tokenizeCacheEntries) &&
            [0, 1024, 2048, 4096, 8192, 16384, 32768].contains(prefillChunk)
        }
    }

    private struct Interface: Codable {
        let appearanceMode: AppAppearanceMode
        let accentColor: AppAccentColor
        let textSize: ChatTextSize
        let interfaceTextSize: InterfaceTextSize
        let chatColumn: ChatColumnWidth
        let audioPlayerStyle: AudioPlayerStyle
        let compactMode: Bool
        let sidebarShow3D: Bool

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
            if defaults === UserDefaults.standard { InterfaceTextScale.shared.size = interfaceTextSize }
            defaults.set(appearanceMode.rawValue, forKey: InterfacePrefKey.appearanceMode)
            defaults.set(accentColor.rawValue, forKey: InterfacePrefKey.accentColor)
            defaults.set(textSize.rawValue, forKey: InterfacePrefKey.textSize)
            defaults.set(interfaceTextSize.rawValue, forKey: InterfacePrefKey.interfaceTextSize)
            defaults.set(chatColumn.rawValue, forKey: InterfacePrefKey.chatColumn)
            defaults.set(audioPlayerStyle.rawValue, forKey: InterfacePrefKey.audioPlayerStyle)
            defaults.set(compactMode, forKey: InterfacePrefKey.compactMode)
            defaults.set(sidebarShow3D, forKey: InterfacePrefKey.sidebarShow3D)
        }
    }
}
