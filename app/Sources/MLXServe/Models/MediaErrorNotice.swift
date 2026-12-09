import Foundation

/// A failed media generation, classified against the server's live resident models.
///
/// When a generation refuses to start for lack of memory and another idle local
/// model is currently loaded, the pane explains which model(s) hold memory and
/// offers one-click unload + retry instead of a raw HTTP/server error.
struct MediaErrorNotice: Equatable {

    struct LoadedModel: Equatable {
        let id: String
        let displayName: String
        let bytesResident: UInt64
    }

    /// Live serving state from `/metrics.json`; `.unknown` fails closed so we
    /// never unload a model that might be serving when metrics are unavailable.
    enum ServingStatus: Equatable {
        case known(busy: Bool, models: Set<String>)
        case unknown
    }

    enum UnloadOutcome: Equatable {
        case completed
        case cancelled
        case skippedBusy([String])
        case servingStatusUnknown
        case failed(failedIds: [String], detail: String)
    }

    let rawMessage: String
    /// True whenever the failure was caused by a memory / GPU headroom shortage,
    /// independent of whether another model is available to unload.
    let isMemoryFailure: Bool
    /// Idle local resident models other than the requested one that can be unloaded.
    let otherModels: [LoadedModel]
    /// Other local resident models skipped because the server is currently serving them.
    let busyModels: [LoadedModel]

    var canUnloadAndRetry: Bool { !otherModels.isEmpty }
    var otherModelIds: [String] { otherModels.map(\.id) }

    static func plain(_ message: String) -> MediaErrorNotice {
        MediaErrorNotice(
            rawMessage: message,
            isMemoryFailure: isMemoryFailure(message),
            otherModels: [],
            busyModels: []
        )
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

    static func partitionLoadedModels(
        from models: [ModelInfo],
        requestedRepo: String,
        requestedDirBasename: String?,
        loadedModelId: String?,
        servingStatus: ServingStatus = .known(busy: false, models: [])
    ) -> (idle: [LoadedModel], busy: [LoadedModel]) {
        guard case .known(let serverBusy, let servingModels) = servingStatus else {
            return ([], [])
        }
        var idle: [LoadedModel] = []
        var busy: [LoadedModel] = []
        for m in models {
            guard m.loaded, m.lanPeer == nil, m.provider == nil else { continue }
            if let loadedId = loadedModelId, m.name == loadedId { continue }
            if VideoGenService.entryMatches(id: m.name, repo: requestedRepo, dirBasename: requestedDirBasename) { continue }
            let entry = LoadedModel(
                id: m.name,
                displayName: ModelDisplayName.pretty(m.name),
                bytesResident: m.bytesResident
            )
            // Servers with `/metrics.json` `sessions` name each serving model; older servers only report `busy`.
            let isServing = servingModels.contains(m.name)
                || (serverBusy && servingModels.isEmpty)
            if isServing {
                busy.append(entry)
            } else {
                idle.append(entry)
            }
        }
        let bySizeThenName: (LoadedModel, LoadedModel) -> Bool = { lhs, rhs in
            if lhs.bytesResident != rhs.bytesResident {
                return lhs.bytesResident > rhs.bytesResident
            }
            return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
        }
        idle.sort(by: bySizeThenName)
        busy.sort(by: bySizeThenName)
        return (idle, busy)
    }

    static func resolve(
        message: String,
        models: [ModelInfo],
        requestedRepo: String,
        requestedDirBasename: String?,
        loadedModelId: String?,
        isRemote: Bool,
        servingStatus: ServingStatus = .known(busy: false, models: [])
    ) -> MediaErrorNotice {
        let memory = isMemoryFailure(message)
        guard !isRemote, memory else {
            return MediaErrorNotice(
                rawMessage: message,
                isMemoryFailure: memory,
                otherModels: [],
                busyModels: []
            )
        }
        let (idle, busy) = partitionLoadedModels(
            from: models,
            requestedRepo: requestedRepo,
            requestedDirBasename: requestedDirBasename,
            loadedModelId: loadedModelId,
            servingStatus: servingStatus
        )
        return MediaErrorNotice(
            rawMessage: message,
            isMemoryFailure: true,
            otherModels: idle,
            busyModels: busy
        )
    }

    // MARK: - Live server helpers

    /// Query `/v1/models` and `/metrics.json` live on memory failures so we never
    /// act on stale rows or offer to unload a model that may be actively serving.
    @MainActor
    static func resolveLive(
        message: String,
        server: ServerManager,
        requestedRepo: String,
        loadedModelId: String?,
        isRemote: Bool
    ) async -> MediaErrorNotice {
        let memory = isMemoryFailure(message)
        guard !isRemote, server.status == .running, memory else {
            return MediaErrorNotice(
                rawMessage: message,
                isMemoryFailure: memory,
                otherModels: [],
                busyModels: []
            )
        }
        let live = (try? await server.api.fetchAllModels(port: server.port)) ?? []
        let throughput = try? await server.api.fetchThroughput(port: server.port)
        let status: ServingStatus = throughput.map { .known(busy: $0.busy, models: $0.servingModels) } ?? .unknown
        let dirBase = ServerManager.resolveModelDir(repo: requestedRepo)
            .map { URL(fileURLWithPath: $0).lastPathComponent }
        return resolve(
            message: message,
            models: live,
            requestedRepo: requestedRepo,
            requestedDirBasename: dirBase,
            loadedModelId: loadedModelId,
            isRemote: false,
            servingStatus: status
        )
    }

    /// Unload each model id in order, failing closed if serving status is unknown
    /// or any target is actively serving, and reporting every id that failed.
    static func unloadModels(
        _ ids: [String],
        serving: () async -> ServingStatus = { .known(busy: false, models: []) },
        unload: (String) async throws -> Void
    ) async -> UnloadOutcome {
        if Task.isCancelled { return .cancelled }
        let status = await serving()
        if Task.isCancelled { return .cancelled }

        let busyIds: [String]
        switch status {
        case .unknown:
            return .servingStatusUnknown
        case .known(let busy, let models):
            if !models.isEmpty {
                busyIds = ids.filter { models.contains($0) }
            } else if busy {
                busyIds = ids
            } else {
                busyIds = []
            }
        }
        if !busyIds.isEmpty {
            return .skippedBusy(busyIds)
        }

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
                failedIds.append(id)
                if firstDetail == nil { firstDetail = error.localizedDescription }
            }
        }
        if Task.isCancelled { return .cancelled }
        if !failedIds.isEmpty {
            return .failed(failedIds: failedIds, detail: firstDetail ?? "")
        }
        return .completed
    }

    @MainActor
    static func unloadModels(_ ids: [String], server: ServerManager) async -> UnloadOutcome {
        await unloadModels(
            ids,
            serving: {
                let live = try? await server.api.fetchThroughput(port: server.port)
                return live.map { .known(busy: $0.busy, models: $0.servingModels) } ?? .unknown
            },
            unload: { id in
                try await server.unloadModel(id: id)
            }
        )
    }

    // MARK: - Display copy

    var displayMessage: String {
        if !otherModels.isEmpty {
            let idleCopy: String
            if otherModels.count == 1 {
                idleCopy = L10n.format(
                    "Not enough memory to start generation because %@ is currently loaded in memory. Unload it to free memory and retry.",
                    Self.formattedLabel(for: otherModels[0])
                )
            } else {
                let names = otherModels.map(Self.formattedLabel(for:)).joined(separator: ", ")
                idleCopy = L10n.format(
                    "Not enough memory to start generation because other models (%@) are currently loaded in memory. Unload them to free memory and retry.",
                    names
                )
            }
            guard !busyModels.isEmpty else { return idleCopy }
            let busyNote: String
            if busyModels.count == 1 {
                busyNote = L10n.format(
                    "%@ is currently serving a request and will not be unloaded.",
                    Self.formattedLabel(for: busyModels[0])
                )
            } else {
                let busyNames = busyModels.map(Self.formattedLabel(for:)).joined(separator: ", ")
                busyNote = L10n.format(
                    "%@ are currently serving requests and will not be unloaded.",
                    busyNames
                )
            }
            return "\(idleCopy) \(busyNote)"
        }
        if !busyModels.isEmpty {
            if busyModels.count == 1 {
                return L10n.format(
                    "Not enough memory to start generation because %@ is currently serving a request. Wait for it to finish, then unload it and retry.",
                    Self.formattedLabel(for: busyModels[0])
                )
            }
            let names = busyModels.map(Self.formattedLabel(for:)).joined(separator: ", ")
            return L10n.format(
                "Not enough memory to start generation because other models (%@) are currently serving requests. Wait for them to finish, then unload them and retry.",
                names
            )
        }
        return rawMessage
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

    static func unknownServingStatusMessage() -> String {
        L10n.text("Couldn't verify whether other models are currently serving requests. Unload them manually from the menu bar and retry.")
    }

    private static func formattedLabel(for model: LoadedModel) -> String {
        guard model.bytesResident >= 100 * 1_048_576 else { return model.displayName }
        let gb = Double(model.bytesResident) / 1_073_741_824.0
        return String(format: "%@ (%.1f GB)", locale: Locale(identifier: "en_US_POSIX"), model.displayName, gb)
    }
}
