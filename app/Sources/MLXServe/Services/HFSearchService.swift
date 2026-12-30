import Foundation

/// Weight format filter for the Model Browser's HuggingFace search, one HF `filter`
/// tag set per format. `other` is packs served as published that are neither MLX nor
/// GGUF: NVIDIA ModelOpt today.
enum ModelFormat: String, CaseIterable, Identifiable, Sendable {
    case mlx
    case gguf
    case other

    var id: String { rawValue }

    var label: String {
        switch self {
        case .mlx: return "MLX"
        case .gguf: return "GGUF"
        case .other: return "Other"
        }
    }

    /// HF API `filter` tags to query, each its own request, merged.
    /// Sushi packs are tagged `sushi`, not `mlx`: an STQ one runs on the bundled Sushi engine, the rest on MLX.
    var filterTags: [String] {
        switch self {
        case .mlx: return ["mlx", "sushi"]
        case .gguf: return ["gguf"]
        case .other: return ["modelopt"]
        }
    }
}

@MainActor
class HFSearchService: ObservableObject {
    @Published var models: [HFModel] = []
    @Published var isLoading = false
    @Published var error: String?
    @Published var searchQuery = ""
    // Default to MLX (the native engine's format), not Both — mixing GGUF
    // into the default results buries the recommended MLX builds. GGUF/Both
    // stay one click away in the browser's segmented picker.
    @Published var format: ModelFormat = .mlx
    @Published var sortField: HFSortField = .downloads
    @Published var sortDescending = true
    @Published var hasMore = true
    @Published var isDirectLookup = false

    private let pageSize = 50
    private var currentSkip = 0
    let systemRAM = ProcessInfo.processInfo.physicalMemory
    private let memory = SystemMemoryInfo.current()
    private let environmentProvider: @Sendable () -> [String: String]

    /// All fetched models (unsorted). Sorting is applied client-side on `models`.
    private var fetchedModels: [HFModel] = []

    init(environmentProvider: @escaping @Sendable () -> [String: String] = { LoginShellEnv.huggingFaceEnvironment() }) {
        self.environmentProvider = environmentProvider
    }

    var sortedModels: [HFModel] {
        fetchedModels.sorted { a, b in
            let result: Bool
            switch sortField {
            case .downloads:
                result = (a.downloads ?? 0) > (b.downloads ?? 0)
            case .likes:
                result = (a.likes ?? 0) > (b.likes ?? 0)
            case .lastModified:
                let da = a.lastModifiedDate ?? .distantPast
                let db = b.lastModifiedDate ?? .distantPast
                result = da > db
            case .estimatedSize:
                result = a.estimatedSizeBytes > b.estimatedSizeBytes
            }
            return sortDescending ? result : !result
        }
    }

    func search() async {
        currentSkip = 0
        fetchedModels = []
        models = []
        hasMore = true
        error = nil
        isDirectLookup = false
        let env = environmentProvider()
        let hubBase = DownloadManager.hubBase(environment: env)
        switch Self.searchTarget(for: searchQuery, hubBase: hubBase) {
        case .repo(let repoId, let isExplicitURL):
            await fetchDirectRepo(repoId, isExplicitURL: isExplicitURL, environment: env)
        case .query:
            await fetchPage()
        }
    }

    func loadMore() async {
        guard hasMore, !isLoading else { return }
        await fetchPage()
    }

    func sort(by field: HFSortField) {
        if sortField == field {
            sortDescending.toggle()
        } else {
            sortField = field
            sortDescending = true
        }
        models = sortedModels
    }

    func ramFitness(for model: HFModel) -> RAMFitness {
        RAMFitness.of(bytes: Int64(model.ramEstimateBytes), memory: memory)
    }

    private func fetchPage() async {
        isLoading = true
        defer { isLoading = false }

        // Run one query per active filter tag (MLX / GGUF, or both), all at the
        // same skip so they paginate in lockstep, then merge + dedup (a repo can
        // carry both tags). hasMore stays true while any sub-query fills a page.
        var rawAll: [HFModel] = []
        var anyFull = false
        for tag in format.filterTags {
            guard let raw = await fetchFilterPage(tag: tag) else { continue }
            if raw.count >= pageSize { anyFull = true }
            rawAll.append(contentsOf: raw)
        }

        // Filter out DeepSeek-V4-Flash repos. Also filter out Gemma 4 assistant drafters — they aren't
        // loadable as a chat target on their own, and already have a
        // dedicated home (the Drafters tab), so showing them in Discover
        // (e.g. searching "assistant") was just confusing clutter.
        let filtered = Self.shown(rawAll, format: format).filter { !$0.id.lowercased().contains("deepseek-v4-flash") && !$0.isDrafter }

        var seen = Set(fetchedModels.map { $0.id })
        for m in filtered where !seen.contains(m.id) {
            seen.insert(m.id)
            fetchedModels.append(m)
        }
        models = sortedModels
        currentSkip += pageSize
        hasMore = anyFull

        // Fetch tree-API sizes for any row that came back without a size.
        // Covers two distinct shapes inside `fetchFallbackSizes` →
        // `parseFallbackSize`:
        //   - MLX safetensors repos that didn't ship `safetensors.parameters`
        //     in the search response (older HF metadata): sum the `.safetensors`
        //     shards from the tree.
        //   - GGUF repos: HF never reports a single size for these (each quant
        //     is a separate file). We collect the non-mmproj `.gguf` sizes
        //     and surface a min/max range so the RAM Est column shows
        //     "1.7–8.5 GB" instead of "Unknown".
        // Earlier this filter excluded `isGgufRepo` because the per-quant
        // fetch was deferred to download time — that left the row useless
        // for browsing. Don't add that gate back without first updating
        // `parseFallbackSize` / `HFModel.ramEstimate`.
        let missing = filtered.filter { Self.needsFallbackFetch($0) }
        if !missing.isEmpty {
            Task { await fetchFallbackSizes(for: missing) }
        }
    }

    /// A bare `org/repo` may be a search phrase, so one the Hub does not show falls back to keyword search.
    /// The Hub answers 401, not 404, when an anonymous caller asks for a repo that does not exist.
    private func fetchDirectRepo(_ repoId: String, isExplicitURL: Bool, environment: [String: String]) async {
        guard let url = Self.directModelURL(repoId: repoId, environment: environment) else {
            error = L10n.text("Invalid search URL")
            hasMore = false
            return
        }
        isLoading = true
        var fallbackToTagSearch = false
        do {
            let (data, response) = try await DownloadSession.shared.data(for: DownloadManager.hfApiRequest(url, environment: environment))
            guard let httpResponse = response as? HTTPURLResponse else {
                error = L10n.format("Hugging Face API error (HTTP %lld)", Int64(0))
                hasMore = false
                isLoading = false
                return
            }
            if [401, 404].contains(httpResponse.statusCode) && !isExplicitURL {
                fallbackToTagSearch = true
            } else if httpResponse.statusCode != 200 {
                error = Self.directLookupError(statusCode: httpResponse.statusCode, repoId: repoId)
                hasMore = false
            } else {
                let model = try JSONDecoder().decode(HFModel.self, from: data)
                isDirectLookup = true
                fetchedModels = [model]
                models = [model]
                hasMore = false
                if Self.needsFallbackFetch(model) {
                    await fetchFallbackSizes(for: [model])
                }
            }
        } catch {
            self.error = error.localizedDescription
            hasMore = false
        }
        isLoading = false
        if fallbackToTagSearch {
            await fetchPage()
        }
    }

    nonisolated static func directLookupError(statusCode: Int, repoId: String) -> String {
        switch statusCode {
        case 401, 403:
            return L10n.format("Authentication required for %@ (HTTP %lld). Check your Hugging Face token.", repoId, Int64(statusCode))
        case 404:
            return L10n.format("Repository not found: %@ (HTTP 404)", repoId)
        default:
            return L10n.format("Hugging Face API error (HTTP %lld)", Int64(statusCode))
        }
    }

    /// Fetch one page for a single HF `filter` tag at the current skip. Returns
    /// the raw decoded list (pre-dedup/DSV4-filter) or nil on error.
    private func fetchFilterPage(tag: String) async -> [HFModel]? {
        let env = environmentProvider()
        guard let url = Self.searchURL(query: searchQuery, filter: tag, skip: currentSkip, limit: pageSize, environment: env) else {
            error = L10n.text("Invalid search URL")
            return nil
        }
        do {
            let (data, response) = try await DownloadSession.shared.data(for: DownloadManager.hfApiRequest(url, environment: env))
            guard let httpResponse = response as? HTTPURLResponse, httpResponse.statusCode == 200 else {
                let code = (response as? HTTPURLResponse)?.statusCode ?? 0
                error = L10n.format("Hugging Face API error (HTTP %lld)", Int64(code))
                return nil
            }
            return try JSONDecoder().decode([HFModel].self, from: data)
        } catch {
            self.error = error.localizedDescription
            return nil
        }
    }

    /// The `modelopt` tag spans every architecture NVIDIA quantizes, and the loader serves a few
    /// layouts, so Other lists only those; the other formats list everything and say why.
    nonisolated static func shown(_ models: [HFModel], format: ModelFormat) -> [HFModel] {
        format == .other ? models.filter { $0.incompatibleReason == nil } : models
    }

    enum SearchTarget: Equatable, Sendable {
        case repo(id: String, isExplicitURL: Bool)
        case query(String)
    }

    private nonisolated static let knownHFHosts: Set<String> = [
        "huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co",
    ]

    private nonisolated static let reservedHFRoutePrefixes: Set<String> = [
        "datasets", "spaces", "docs", "settings", "organizations",
        "api", "blog", "papers", "collections", "enterprise",
        "pricing", "join", "login", "oauth", "tasks", "models",
    ]

    private nonisolated static func isValidRepoSegment(_ segment: String) -> Bool {
        guard !segment.isEmpty, segment != ".", segment != ".." else { return false }
        return segment.allSatisfy { ch in
            ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".")
        }
    }

    nonisolated static func searchTarget(
        for rawInput: String,
        hubBase: String = DownloadManager.hubBase()
    ) -> SearchTarget {
        let trimmed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .query("") }

        let hubURL = URL(string: hubBase)
        let hubHost = hubURL?.host?.lowercased()
        let hubPort = hubURL?.port
        let hubBasePath = hubURL?.pathComponents.filter { $0 != "/" } ?? []

        func parseHubURL(_ url: URL) -> String? {
            guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https",
                  let host = url.host?.lowercased(), !host.isEmpty else { return nil }
            let isKnownHF = knownHFHosts.contains(host) && url.port == nil
            let isConfiguredHub = hubHost != nil && host == hubHost && url.port == hubPort
            guard isKnownHF || isConfiguredHub else { return nil }

            var parts = url.pathComponents.filter { $0 != "/" }
            if isConfiguredHub, !hubBasePath.isEmpty, parts.starts(with: hubBasePath) {
                parts = Array(parts.dropFirst(hubBasePath.count))
            }
            guard parts.count >= 2 else { return nil }
            let org = parts[0]
            let repo = parts[1]
            guard !reservedHFRoutePrefixes.contains(org.lowercased()),
                  isValidRepoSegment(org), isValidRepoSegment(repo) else { return nil }
            return "\(org)/\(repo)"
        }

        if trimmed.contains("://") {
            if let url = URL(string: trimmed), let repoId = parseHubURL(url) {
                return .repo(id: repoId, isExplicitURL: true)
            }
            return .query(trimmed)
        }

        let firstComponent = trimmed.split(maxSplits: 1) { $0 == "/" || $0 == "?" || $0 == "#" }
            .first.map { String($0).lowercased() } ?? ""
        let configuredHostPort = hubHost.map { host in
            hubPort.map { "\(host):\($0)" } ?? host
        }
        if knownHFHosts.contains(firstComponent) || firstComponent == configuredHostPort {
            let scheme = (firstComponent == configuredHostPort ? hubURL?.scheme : nil) ?? "https"
            if let url = URL(string: "\(scheme)://\(trimmed)"), let repoId = parseHubURL(url) {
                return .repo(id: repoId, isExplicitURL: true)
            }
            return .query(trimmed)
        }

        if trimmed.rangeOfCharacter(from: .whitespacesAndNewlines) == nil {
            let candidate = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
            let parts = candidate.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            if parts.count == 2, isValidRepoSegment(parts[0]), isValidRepoSegment(parts[1]) {
                return .repo(id: "\(parts[0])/\(parts[1])", isExplicitURL: false)
            }
        }

        return .query(trimmed)
    }

    nonisolated static func directModelURL(
        repoId: String,
        environment: [String: String] = LoginShellEnv.huggingFaceEnvironment()
    ) -> URL? {
        let encoded = repoId
            .split(separator: "/", omittingEmptySubsequences: false)
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        return DownloadManager.hubURL("/api/models/\(encoded)", environment: environment)
    }

    /// Build the HF API query URL for the given page parameters. Exposed for tests.
    nonisolated static func searchURL(
        query: String,
        filter: String,
        skip: Int,
        limit: Int,
        environment: [String: String] = LoginShellEnv.huggingFaceEnvironment()
    ) -> URL? {
        var components = URLComponents(string: DownloadManager.hubBase(environment: environment) + "/api/models")!
        var items: [URLQueryItem] = [
            URLQueryItem(name: "filter", value: filter),
            URLQueryItem(name: "sort", value: "downloads"),
            URLQueryItem(name: "direction", value: "-1"),
            URLQueryItem(name: "limit", value: "\(limit)"),
            URLQueryItem(name: "skip", value: "\(skip)"),
        ]
        let q = query.trimmingCharacters(in: .whitespaces)
        if !q.isEmpty { items.append(URLQueryItem(name: "search", value: q)) }
        // `config` carries `model_type` — the field the server dispatches on,
        // and how a media pack (H3, LTX, …) is recognized in search results.
        for field in ["safetensors", "lastModified", "likes", "downloads", "tags", "pipeline_tag", "config"] {
            items.append(URLQueryItem(name: "expand[]", value: field))
        }
        components.queryItems = items
        return components.url
    }

    /// Fetch file sizes from the tree API for models missing metadata.
    /// Branches inside `parseFallbackSize` on what the repo actually ships:
    /// safetensors → sum across shards; single GGUF → that file; multi-quant
    /// GGUF → min/max range so `HFModel.ramEstimate` can surface "1.7–8.5 GB"
    /// instead of an opaque "Unknown".
    private func fetchFallbackSizes(for models: [HFModel]) async {
        let env = environmentProvider()
        await withTaskGroup(of: (String, FallbackSize?, Bool?, String?)?.self) { group in
            for model in models {
                group.addTask {
                    // `?recursive=true` so a sharded GGUF's nested shards are
                    // listed — `parseFallbackSize` sums each quant's shards, so
                    // a subfoldered repo reports a real size instead of "—".
                    guard let url = DownloadManager.hubURL("/api/models/\(model.id)/tree/main?recursive=true", environment: env) else { return nil }
                    guard let (data, response) = try? await DownloadSession.shared.data(for: DownloadManager.hfApiRequest(url, environment: env)),
                          let http = response as? HTTPURLResponse, http.statusCode == 200,
                          let raw = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return nil }
                    let entries = Self.treeEntries(from: raw)
                    // A media repo's tree also settles whether it's downloadable
                    // at all: the family bundle's own ready markers, checked
                    // before any bytes move.
                    var verified: Bool? = nil
                    if let arch = model.mediaFamilyModelType,
                       let bundle = CustomMediaModels.bundle(arch: arch, repoId: model.id) {
                        let component = bundle.components[0]
                        var index: Data?
                        if component.requiresModelWeights,
                           let name = MediaComponent.weightIndices.first(where: { name in entries.contains { $0.path == name } }),
                           let url = DownloadManager.hubURL("/\(model.id)/resolve/main/\(name)", environment: env),
                           let (data, response) = try? await DownloadSession.shared.data(for: DownloadManager.hfApiRequest(url, environment: env)),
                           (response as? HTTPURLResponse)?.statusCode == 200 {
                            index = data
                        }
                        verified = Self.mediaStructureSatisfied(component: component, files: entries, index: index)
                    }
                    // Native Mistral repositories may have only params.json and no architecture tag.
                    var probedModelType: String? = nil
                    if model.config?.modelType == nil,
                       entries.contains(where: { $0.path == "params.json" }),
                       let paramsURL = DownloadManager.hubURL("/\(model.id)/resolve/main/params.json", environment: env),
                       let (paramsData, paramsResp) = try? await DownloadSession.shared.data(for: DownloadManager.hfApiRequest(paramsURL, environment: env)),
                       let paramsHTTP = paramsResp as? HTTPURLResponse, paramsHTTP.statusCode == 200,
                       DownloadManager.isMistralLarge5Params(data: paramsData) {
                        probedModelType = "mistral_large5"
                    }
                    return (model.id, Self.parseFallbackSize(files: entries), verified, probedModelType)
                }
            }
            for await result in group {
                guard let (id, fb, verified, probedModelType) = result else { continue }
                if let idx = fetchedModels.firstIndex(where: { $0.id == id }) {
                    if let verified { fetchedModels[idx].mediaStructureVerified = verified }
                    if let probedModelType {
                        let existing = fetchedModels[idx].config
                        fetchedModels[idx].config = HFConfigMeta(
                            modelType: probedModelType,
                            diffusers: existing?.diffusers,
                            architectures: existing?.architectures
                        )
                    }
                    guard let fb else { continue }
                    switch fb {
                    case .safetensorsSum(let bytes):
                        fetchedModels[idx].fallbackSizeBytes = bytes
                    case .ggufSingle(let bytes):
                        fetchedModels[idx].fallbackSizeBytes = bytes
                        fetchedModels[idx].hasGgufFiles = true
                    case .ggufRange(let lo, let hi):
                        fetchedModels[idx].ggufMinSizeBytes = lo
                        fetchedModels[idx].ggufMaxSizeBytes = hi
                        fetchedModels[idx].hasGgufFiles = true
                        // Also seed fallbackSizeBytes with the max so sorting
                        // and any code reading `estimatedSizeBytes` still has
                        // a single number to work with (conservative-high).
                        fetchedModels[idx].fallbackSizeBytes = hi
                    case .mlxVariants(let variants):
                        fetchedModels[idx].mlxVariants = variants
                        // Same conservative-high seed as the GGUF range.
                        fetchedModels[idx].fallbackSizeBytes = variants.map(\.sizeBytes).max()
                    }
                }
            }
        }
        self.models = sortedModels
    }

    /// Whether a model row needs a tree-API fallback fetch to populate its
    /// size. True when the search response didn't carry weight metadata
    /// (`estimatedSizeBytes == 0`) AND the row is one mlx-serve can actually
    /// load (`isCompatible`). Crucially: GGUF rows pass — they NEVER carry
    /// safetensors metadata, so `estimatedSizeBytes == 0` is the norm for
    /// them and they're exactly the case the GGUF range in
    /// `parseFallbackSize` was added to serve. Pulled out for unit testing
    /// — gating GGUF out here was the bug that re-surfaced "Unknown" in the
    /// Model Browser even after `parseFallbackSize` learned about GGUF.
    nonisolated static func needsFallbackFetch(_ model: HFModel) -> Bool {
        // A media repo needs the tree regardless of size metadata: the fetch
        // is what verifies its structure and earns (or denies) the Download
        // button. Once verified either way, never refetched.
        if model.isServedMediaRepo { return model.mediaStructureVerified == nil }
        return (model.estimatedSizeBytes == 0 || model.sizeIsPricedFromName) && model.isCompatible
    }

    nonisolated static func mediaStructureSatisfied(component: MediaComponent, files: [TreeFileEntry], index: Data? = nil) -> Bool {
        guard mediaStructureSatisfied(markers: component.readyMarkers, files: files) else { return false }
        guard component.requiresModelWeights else { return true }
        let names = Set(files.map(\.path))
        return component.weightsPresent(files: names, index: index, numberedShards: MediaComponent.numberedShardCount(names))
    }

    /// Marker check against a repo TREE: a marker names a file (exact path)
    /// or a directory (something must live under it). The markers are the
    /// family bundle's own `readyMarkers` — the same contract a finished
    /// download is checked against, applied before any bytes move.
    nonisolated static func mediaStructureSatisfied(markers: [String], files: [TreeFileEntry]) -> Bool {
        markers.allSatisfy { m in
            files.contains { $0.path == m || $0.path.hasPrefix(m + "/") }
        }
    }

    // MARK: - Pure tree-parsing helpers (testable without a network)

    /// Typed view of a single HF tree-API entry — extracted so
    /// `parseFallbackSize` is a pure function over plain values rather than
    /// `[[String: Any]]` (which is awkward to construct in tests).
    struct TreeFileEntry: Equatable, Sendable {
        let path: String
        let size: Int64
    }

    /// Result of inspecting a repo's tree for a fallback size. Distinguishes
    /// the three shapes mlx-serve cares about so HFSearchService can route
    /// to the right field on `HFModel`.
    enum FallbackSize: Equatable, Sendable {
        case safetensorsSum(Int64)                    // all .safetensors shards summed
        case ggufSingle(Int64)                        // a single non-mmproj .gguf
        case ggufRange(min: Int64, max: Int64)        // smallest + largest non-mmproj .gguf
        case mlxVariants([MlxVariant])                // one complete model per subfolder
    }

    /// Convert the raw `[[String: Any]]` HF tree response into typed entries.
    /// Drops anything that isn't a `file`, has an unreadable size, or has no
    /// path. `nonisolated` so tests can drive it without spinning up a
    /// `@MainActor` instance.
    nonisolated static func treeEntries(from raw: [[String: Any]]) -> [TreeFileEntry] {
        raw.compactMap { entry -> TreeFileEntry? in
            guard (entry["type"] as? String) == "file",
                  let path = entry["path"] as? String else { return nil }
            let size: Int64
            if let i64 = entry["size"] as? Int64 { size = i64 }
            else if let i = entry["size"] as? Int { size = Int64(i) }
            else { return nil }
            return TreeFileEntry(path: path, size: size)
        }
    }

    /// Decide which fallback-size shape to record for a model given its
    /// tree-API file list. Safetensors wins when present (matches existing
    /// behavior). Otherwise the servable `.gguf` files are folded into quants
    /// (shard groups) and each quant's shards are SUMMED — single quant →
    /// `ggufSingle`, two or more → `ggufRange` (min, max) across the quant
    /// totals. Returns nil when the repo has neither (the caller leaves the
    /// model with `ramEstimate == "Unknown"`).
    ///
    /// Why exclude:
    /// - mmproj / tokenizer sidecars: CLIP encoders / speech tokenizers, not
    ///   loadable as LLMs — `DownloadManager.isSupportedGguf` filters them
    ///   everywhere else; mirror that here so the row's size doesn't pull in a
    ///   200 MB sidecar the user can't actually pick.
    /// - files < 1 MB: README stubs / LFS pointer files that occasionally show
    ///   up with non-zero sizes; would skew the min downward.
    ///
    /// Split shards (`<quant>/<quant>-00001-of-MMMMM.gguf`) are NOT excluded any
    /// more — they're summed into their quant, since the download path now
    /// reassembles a sharded quant.
    nonisolated static func parseFallbackSize(files: [TreeFileEntry]) -> FallbackSize? {
        // Checked FIRST: a repo shipping one model per subfolder has no single
        // size, and the plain sum below would report every quant added together
        // (~20 GB for a 2.6B model) as if it were one download.
        let variants = MlxVariantScan.variants(files: files)
        if !variants.isEmpty { return .mlxVariants(variants) }

        // DeepSeek-V4.1's `engram/` tables are read from disk, never resident.
        let safetensorsSum = files
            .filter { $0.path.hasSuffix(".safetensors") && !$0.path.hasPrefix("engram/") }
            .reduce(Int64(0)) { $0 + $1.size }
        if safetensorsSum > 0 {
            return .safetensorsSum(safetensorsSum)
        }

        let sizeByPath: [String: Int64] = Dictionary(
            files
                .filter { DownloadManager.isSupportedGguf($0.path) && $0.size >= 1_000_000 }
                .map { ($0.path, $0.size) },
            uniquingKeysWith: { first, _ in first }
        )
        let quantTotals: [Int64] = GgufQuant.groupQuants(Array(sizeByPath.keys))
            .map { quant in quant.allFiles.reduce(Int64(0)) { $0 + (sizeByPath[$1] ?? 0) } }
            .filter { $0 > 0 }
            .sorted()

        guard let lo = quantTotals.first else { return nil }
        let hi = quantTotals.last ?? lo
        return lo == hi ? .ggufSingle(lo) : .ggufRange(min: lo, max: hi)
    }
}
