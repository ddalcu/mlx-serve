import Foundation

/// A failed media generation, classified against the server's live resident models.
///
/// When a generation refuses to start for lack of memory and another local model
/// is currently loaded, the pane explains which model(s) hold memory and offers
/// one-click unload + retry instead of a raw HTTP/server error.
struct MediaErrorNotice: Equatable {

    struct LoadedModel: Equatable {
        let id: String
        let displayName: String
        let bytesResident: UInt64
    }

    let rawMessage: String
    /// Local resident models other than the requested one; empty unless memory
    /// blocked a local run while at least one other model was loaded.
    let otherModels: [LoadedModel]

    var canUnloadAndRetry: Bool { !otherModels.isEmpty }
    var otherModelIds: [String] { otherModels.map(\.id) }

    static func plain(_ message: String) -> MediaErrorNotice {
        MediaErrorNotice(rawMessage: message, otherModels: [])
    }

    // MARK: - Classification

    private static let memoryPhrases = [
        "not enough memory",
        "not enough free memory",
        "insufficient memory",
        "insufficientmemory",
        "out of memory",
        "outofmemory",
        "out_of_memory",
        "does not fit in memory",
        "needs more gpu memory",
    ]

    static func isMemoryFailure(_ message: String) -> Bool {
        let lower = message.lowercased()
        if memoryPhrases.contains(where: { lower.contains($0) }) { return true }
        return lower.contains("needs ~")
            && (lower.contains("gb is available") || lower.contains("gb is free"))
    }

    /// Registry ids are `org/model` for discovered dirs, or an absolute path /
    /// bare basename for path-registered models — match any of those shapes.
    static func entryMatches(id: String, repo: String, dirBasename: String?) -> Bool {
        if id == repo { return true }
        guard let base = dirBasename, !base.isEmpty else { return false }
        return id == base || id.hasSuffix("/" + base)
    }

    static func otherLoadedModels(
        from models: [ModelInfo],
        requestedRepo: String,
        requestedDirBasename: String?,
        loadedModelId: String?
    ) -> [LoadedModel] {
        models.compactMap { m -> LoadedModel? in
            guard m.loaded, m.lanPeer == nil, m.provider == nil else { return nil }
            if let loadedId = loadedModelId, m.name == loadedId { return nil }
            if entryMatches(id: m.name, repo: requestedRepo, dirBasename: requestedDirBasename) { return nil }
            return LoadedModel(
                id: m.name,
                displayName: ModelDisplayName.pretty(m.name),
                bytesResident: m.bytesResident
            )
        }
        .sorted { lhs, rhs in
            if lhs.bytesResident != rhs.bytesResident {
                return lhs.bytesResident > rhs.bytesResident
            }
            return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
        }
    }

    static func resolve(
        message: String,
        models: [ModelInfo],
        requestedRepo: String,
        requestedDirBasename: String?,
        loadedModelId: String?,
        isRemote: Bool
    ) -> MediaErrorNotice {
        guard !isRemote, isMemoryFailure(message) else {
            return .plain(message)
        }
        let others = otherLoadedModels(
            from: models,
            requestedRepo: requestedRepo,
            requestedDirBasename: requestedDirBasename,
            loadedModelId: loadedModelId
        )
        return MediaErrorNotice(rawMessage: message, otherModels: others)
    }

    // MARK: - Live server helpers

    /// Query `/v1/models` live on memory failures so we never act on stale rows
    /// after a crash or external unload.
    @MainActor
    static func resolveLive(
        message: String,
        server: ServerManager,
        requestedRepo: String,
        loadedModelId: String?,
        isRemote: Bool
    ) async -> MediaErrorNotice {
        guard !isRemote, server.status == .running, isMemoryFailure(message) else {
            return .plain(message)
        }
        let live = (try? await server.api.fetchAllModels(port: server.port)) ?? []
        let dirBase = ServerManager.resolveModelDir(repo: requestedRepo)
            .map { URL(fileURLWithPath: $0).lastPathComponent }
        return resolve(
            message: message,
            models: live,
            requestedRepo: requestedRepo,
            requestedDirBasename: dirBase,
            loadedModelId: loadedModelId,
            isRemote: false
        )
    }

    /// Unload each model id in order; returns `false` if cancelled mid-way.
    @MainActor
    static func unloadModels(_ ids: [String], server: ServerManager) async -> Bool {
        for id in ids {
            if Task.isCancelled { return false }
            try? await server.unloadModel(id: id)
        }
        return !Task.isCancelled
    }

    // MARK: - Display copy

    var displayMessage: String {
        guard !otherModels.isEmpty else { return rawMessage }
        if otherModels.count == 1 {
            return L10n.format(
                "Not enough memory to start generation because %@ is currently loaded in memory. Unload it to free memory and retry.",
                Self.formattedLabel(for: otherModels[0])
            )
        }
        let names = otherModels.map(Self.formattedLabel(for:)).joined(separator: ", ")
        return L10n.format(
            "Not enough memory to start generation because other models (%@) are currently loaded in memory. Unload them to free memory and retry.",
            names
        )
    }

    private static func formattedLabel(for model: LoadedModel) -> String {
        guard model.bytesResident >= 100 * 1_048_576 else { return model.displayName }
        let gb = Double(model.bytesResident) / 1_073_741_824.0
        return String(format: "%@ (%.1f GB)", locale: Locale(identifier: "en_US_POSIX"), model.displayName, gb)
    }
}
