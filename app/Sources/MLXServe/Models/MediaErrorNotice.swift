import Foundation

/// A failed media generation, classified from the server's typed error response
/// against `/v1/models` so the pane offers one-click unload + retry when another
/// local model holds memory.
struct MediaErrorNotice: Equatable {

    struct LoadedModel: Equatable {
        let id: String
        let displayName: String
        let bytesResident: UInt64
    }

    enum UnloadOutcome: Equatable {
        case completed
        case cancelled
        case skippedBusy([String])
        case failed(failedIds: [String], detail: String)
    }

    let rawMessage: String
    /// True whenever the server reported a typed memory shortage (`out_of_memory` / `insufficient_memory`).
    let isMemoryFailure: Bool
    /// Other locally loaded models that can be unloaded with `if_idle: true`.
    let otherModels: [LoadedModel]

    var canUnloadAndRetry: Bool { !otherModels.isEmpty }
    var otherModelIds: [String] { otherModels.map(\.id) }

    static func plain(_ message: String, isMemoryFailure: Bool = false) -> MediaErrorNotice {
        MediaErrorNotice(rawMessage: message, isMemoryFailure: isMemoryFailure, otherModels: [])
    }

    // MARK: - Classification

    static func isMemoryCode(_ code: String?) -> Bool {
        code == "out_of_memory" || code == "insufficient_memory"
    }

    static func isMemoryError(_ error: Error) -> Bool {
        switch error {
        case let APIError.badStatus(_, _, errorType):
            return isMemoryCode(errorType)
        case let MediaGenError.server(_, code):
            return isMemoryCode(code)
        default:
            return false
        }
    }

    static func resolve(
        message: String,
        isMemoryFailure: Bool,
        models: [ModelInfo],
        requestedRepo: String,
        requestedDirBasename: String?,
        loadedModelId: String?,
        isRemote: Bool
    ) -> MediaErrorNotice {
        guard !isRemote, isMemoryFailure else {
            return plain(message, isMemoryFailure: isMemoryFailure)
        }
        var others: [LoadedModel] = []
        for m in models {
            guard m.loaded, m.lanPeer == nil, m.provider == nil else { continue }
            if let loadedId = loadedModelId, m.name == loadedId { continue }
            if VideoGenService.entryMatches(id: m.name, repo: requestedRepo, dirBasename: requestedDirBasename) { continue }
            others.append(LoadedModel(
                id: m.name,
                displayName: ModelDisplayName.pretty(m.name),
                bytesResident: m.bytesResident
            ))
        }
        others.sort { lhs, rhs in
            if lhs.bytesResident != rhs.bytesResident { return lhs.bytesResident > rhs.bytesResident }
            return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
        }
        return MediaErrorNotice(rawMessage: message, isMemoryFailure: true, otherModels: others)
    }

    // MARK: - Live server helpers

    @MainActor
    static func resolveLive(
        error: Error,
        message: String? = nil,
        server: ServerManager,
        requestedRepo: String,
        loadedModelId: String?,
        isRemote: Bool
    ) async -> MediaErrorNotice {
        let raw = message ?? error.localizedDescription
        let memory = isMemoryError(error)
        guard !isRemote, server.status == .running, memory else {
            return plain(raw, isMemoryFailure: memory)
        }
        let live = (try? await server.api.fetchAllModels(port: server.port)) ?? []
        let dirBase = server.resolveModelDir(requestedRepo)
            .map { URL(fileURLWithPath: $0).lastPathComponent }
        return resolve(
            message: raw,
            isMemoryFailure: true,
            models: live,
            requestedRepo: requestedRepo,
            requestedDirBasename: dirBase,
            loadedModelId: loadedModelId,
            isRemote: false
        )
    }

    /// Send `if_idle: true` for every target model, collecting 409 busy refusals
    /// and unexpected errors instead of aborting remaining idle unloads.
    static func unloadModels(
        _ ids: [String],
        unload: (String) async throws -> Void
    ) async -> UnloadOutcome {
        if Task.isCancelled { return .cancelled }
        var busyIds: [String] = []
        var failedIds: [String] = []
        var firstDetail: String? = nil
        for id in ids {
            if Task.isCancelled { return .cancelled }
            do {
                try await unload(id)
            } catch is CancellationError {
                return .cancelled
            } catch let urlError as URLError where urlError.code == .cancelled {
                return .cancelled
            } catch {
                if case let APIError.badStatus(code, _, errorType) = error,
                   code == 409 || errorType == "model_busy" {
                    busyIds.append(id)
                    continue
                }
                failedIds.append(id)
                if firstDetail == nil { firstDetail = error.localizedDescription }
            }
        }
        if Task.isCancelled { return .cancelled }
        if !failedIds.isEmpty {
            return .failed(failedIds: failedIds, detail: firstDetail ?? "")
        }
        if !busyIds.isEmpty {
            return .skippedBusy(busyIds)
        }
        return .completed
    }

    @MainActor
    static func unloadModels(_ ids: [String], server: ServerManager) async -> UnloadOutcome {
        await unloadModels(ids) { id in
            try await server.unloadModel(id: id, ifIdle: true)
        }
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

    static func unloadFailureMessage(failedIds: [String], detail: String) -> String {
        let names = failedIds.map(ModelDisplayName.pretty).joined(separator: ", ")
        let trimmed = detail.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return L10n.format("Couldn't unload %@.", names)
        }
        return L10n.format("Couldn't unload %@: %@", names, trimmed)
    }

    static func busyUnloadMessage(busyIds: [String]) -> String {
        let names = busyIds.map(ModelDisplayName.pretty).joined(separator: ", ")
        if busyIds.count == 1 {
            return L10n.format(
                "Skipped unloading %@ because it is currently serving a request. Wait for it to finish and retry.",
                names
            )
        }
        return L10n.format(
            "Skipped unloading %@ because they are currently serving requests. Wait for them to finish and retry.",
            names
        )
    }

    private static func formattedLabel(for model: LoadedModel) -> String {
        guard model.bytesResident >= 100 * 1_048_576 else { return model.displayName }
        let gb = Double(model.bytesResident) / 1_073_741_824.0
        return String(format: "%@ (%.1f GB)", locale: Locale(identifier: "en_US_POSIX"), model.displayName, gb)
    }
}
