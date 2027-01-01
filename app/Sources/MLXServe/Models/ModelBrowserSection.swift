import Foundation

/// The Model Browser's sidebar destinations.
enum ModelBrowserSection: String, CaseIterable, Identifiable, Hashable {
    /// Everything on this Mac that the tray picker can offer, grouped by source.
    case myModels
    /// Curated checkpoints grouped by family, with recommendations for this Mac.
    case recommended
    /// Search HuggingFace. On-disk models stay listed here, marked, never hidden.
    case discover
    /// The transfer queue: in-flight and failed downloads.
    case downloads
    /// Media-gen model catalog (image/audio/video/music/sound, and the recommended 3D model), grouped by modality.
    case media
    /// Outside plugins: the catalog, installed ones with their switches, and agent install instructions.
    case plugins

    static func defaultSection(hasChatModels: Bool) -> ModelBrowserSection {
        hasChatModels ? .myModels : .recommended
    }

    var id: String { rawValue }

    var title: String {
        switch self {
        case .recommended: return "Recommended"
        case .discover:     return "Discover"
        case .myModels:     return "My Models"
        case .downloads:    return "Downloads"
        case .media:        return "Media"
        case .plugins:      return "Plugins"
        }
    }

    var systemImage: String {
        switch self {
        case .recommended: return "star"
        case .discover:     return "magnifyingglass"
        case .myModels:     return "internaldrive"
        case .downloads:    return "arrow.down.circle"
        case .media:        return "photo.on.rectangle.angled"
        case .plugins:      return "puzzlepiece.extension"
        }
    }

    /// The HuggingFace search field, the weight-format picker, and the Search
    /// button. They belong to Discover alone — rendering them above a
    /// filesystem list is what made the old toggle read as a filter.
    var showsSearchControls: Bool { self == .discover }

    /// Panes that render on-disk state, and therefore need the periodic
    /// `refreshModels()` rescan while bytes are landing.
    private var showsDiskState: Bool { self == .myModels || self == .downloads }

    /// Whether to run the 1 Hz disk rescan: only on a pane that shows on-disk
    /// state, and only while a download is actually in flight, so it
    /// self-terminates. Discover doesn't need it — its rows re-evaluate off
    /// `DownloadManager`'s published state.
    static func shouldLivePoll(section: ModelBrowserSection, hasActiveDownloads: Bool) -> Bool {
        hasActiveDownloads && section.showsDiskState
    }
}

/// Sidebar badge counts. A zero count shows no badge at all rather than a "0".
struct ModelBrowserBadgeCounts: Equatable {
    let myModels: Int
    /// Downloading *or* failed — both want the user's attention, and both are
    /// what the Downloads pane lists.
    let activeDownloads: Int
    /// Media bundles fully on disk: the ones the Media pane lists.
    let mediaReady: Int

    /// The live counts, from the two objects that hold them. ONE place, because
    /// the sidebar renders the badges and the panes render what they count — a
    /// second copy of this arithmetic is how a badge starts disagreeing with the
    /// list it sits next to.
    static func live(localModelCount: Int,
                     activeDownloadCount: Int,
                     mediaReadyCount: Int) -> ModelBrowserBadgeCounts {
        ModelBrowserBadgeCounts(myModels: localModelCount,
                                activeDownloads: activeDownloadCount,
                                mediaReady: mediaReadyCount)
    }

    func badge(for section: ModelBrowserSection) -> String? {
        let n: Int
        switch section {
        case .recommended: return nil
        case .discover:     return nil
        case .myModels:     n = myModels
        case .downloads:    n = activeDownloads
        case .media:        n = mediaReady
        case .plugins:      return nil
        }
        return n > 0 ? "\(n)" : nil
    }
}

/// What a browser row's action cell should offer. Pure so the branch ladder is
/// testable; the view maps each case onto a control (a GGUF repo renders
/// `.notDownloaded` as a quant menu, everything else as a button).
enum ModelRowAction: Equatable {
    /// Architecture we can't serve. No action.
    case unsupported
    /// Present on this Mac: offer Use + Delete instead of removing the row.
    case onDisk
    case downloading(progress: Double)
    case failed(resumable: Bool)
    case notDownloaded(resumable: Bool)

    /// Resolution order mirrors the original view's `if` ladder, so behaviour is
    /// unchanged apart from `.onDisk` rows staying visible in Discover.
    static func resolve(
        isCompatible: Bool,
        isReady: Bool,
        status: DownloadManager.DownloadState.Status?,
        hasPartial: Bool,
        progress: Double = 0,
        requiresModelWeights: Bool = false
    ) -> ModelRowAction {
        if !isCompatible { return .unsupported }
        if isReady { return .onDisk }
        guard let status else { return .notDownloaded(resumable: hasPartial) }
        switch status {
        case .completed:   return requiresModelWeights ? .notDownloaded(resumable: hasPartial) : .onDisk
        case .downloading: return .downloading(progress: progress)
        case .failed:      return .failed(resumable: hasPartial)
        case .idle:        return .notDownloaded(resumable: hasPartial)
        case .paused:      return .notDownloaded(resumable: true)
        }
    }
}

/// What a My Models row says about its model: the running server's row decides, the app's selection is the fallback.
enum ModelUseState: Equatable {
    /// Not loaded — offer the Use button.
    case idle
    /// Loaded and serving.
    case inUse
    /// Being loaded.
    case loading
    /// Selected, but the server is stopped — it'll load on next start.
    case selected

    /// A running server's own row for `path` decides, whoever loaded the model; with no row the selection does.
    static func resolve(path: String, selectedPath: String, serverStatus: ServerStatus, rows: [ModelInfo],
                        local: [LocalModel] = []) -> ModelUseState {
        let registry = serverStatus == .running ? rows.filter { $0.lanPeer == nil && $0.provider == nil } : []
        let gguf = path.lowercased().hasSuffix(".gguf")
        let name = gguf ? local.first(where: { $0.path == path })?.name : nil
        if let served = localRow(for: path, name: name, in: registry) {
            if gguf, path != selectedPath, served.loaded || served.state == "loading" {
                let siblings = name.map { name in local.filter { $0.name == name } } ?? local
                let owners = ggufPaths(local: siblings, selectedPath: selectedPath, in: registry)
                if let owner = owners[served.name], owner != path { return .idle }
            }
            if served.state == "loading" { return .loading }
            return served.loaded ? .inUse : .idle
        }
        guard path == selectedPath else { return .idle }
        switch serverStatus {
        case .running:  return .inUse
        case .starting: return .loading
        case .stopped, .error: return .selected
        }
    }

    /// The local server's row for `path`. A GGUF quant's path is its FILE, in the repo folder the server names
    /// or one sub-folder below it, so its parent then grandparent folder is asked, nearest first.
    static func servedRow(for path: String, name: String? = nil, in rows: [ModelInfo]) -> ModelInfo? {
        localRow(for: path, name: name, in: rows.filter { $0.lanPeer == nil && $0.provider == nil })
    }

    /// One registry entry can serve only one quant. Prefer the app's pick, then use the server's
    /// bytewise filename order (including shard subfolders). Explicit file IDs own separate entries.
    static func ggufPaths(local: [LocalModel], selectedPath: String, in registry: [ModelInfo]) -> [String: String] {
        guard !registry.isEmpty else { return [:] }
        var paths: [String: String] = [:]
        for model in local where model.isUsable && model.path.lowercased().hasSuffix(".gguf") {
            guard let row = localRow(for: model.path, name: model.name, in: registry) else { continue }
            if let current = paths[row.name], current.utf8.lexicographicallyPrecedes(model.path.utf8) { continue }
            paths[row.name] = model.path
        }
        if selectedPath.lowercased().hasSuffix(".gguf") {
            let name = local.first(where: { $0.path == selectedPath })?.name
            if let row = localRow(for: selectedPath, name: name, in: registry) { paths[row.name] = selectedPath }
        }
        return paths
    }

    static func localRow(for path: String, name: String? = nil, in local: [ModelInfo]) -> ModelInfo? {
        if path.lowercased().hasSuffix(".gguf") {
            let stem = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
            if let exact = local.first(where: { $0.name == stem || $0.name == path }) { return exact }
        }
        if let row = ModelSettingsApply.row(for: path, name: name, in: local) { return row }
        guard path.lowercased().hasSuffix(".gguf") else { return nil }
        let parent = (path as NSString).deletingLastPathComponent
        return ModelSettingsApply.row(for: parent, in: local)
            ?? ModelSettingsApply.row(for: (parent as NSString).deletingLastPathComponent, in: local)
    }

    var label: String {
        switch self {
        case .idle:     return ""
        case .inUse:    return "In use"
        case .loading:  return "Loading…"
        case .selected: return "Selected"
        }
    }

    /// Tooltip. Says what the state *means* for the server, not what the badge
    /// says. The row renders this verbatim, so the lookup runs here.
    var help: String {
        switch self {
        case .idle:     return ""
        case .inUse:    return L10n.text("This model is loaded and serving requests.")
        case .loading:  return L10n.text("The server is loading this model…")
        case .selected: return L10n.text("This model will load when you start the server.")
        }
    }
}

/// One source-grouped bucket of `My Models`.
struct LocalModelGroup: Identifiable {
    let source: LocalModelSource
    let models: [LocalModel]
    /// Broken folders are grouped by their DEFECT, not by which tool's folder
    /// they happen to sit in — they are not that tool's models, and padding a
    /// tool's section with junk misreports what you have.
    var isDefectGroup: Bool = false
    var id: String { isDefectGroup ? "defect" : source.rawValue }
    var title: String {
        isDefectGroup ? ModelBrowserUse.defectGroupTitle : ModelBrowserUse.groupTitle(source)
    }
}

/// Pure helpers for the "what do I already have, and can I load it?" side of
/// the browser.
enum ModelBrowserUse {

    /// The local model at `path`, if it's something the server can load as its
    /// chat model. Drafters, encoders, and media checkpoints resolve to nil —
    /// they're real files worth listing and deleting, but "Use" would load a
    /// checkpoint that can't serve a completion.
    static func pickableModel(atPath path: String?, in models: [LocalModel]) -> LocalModel? {
        guard let path, !path.isEmpty else { return nil }
        let wanted = normalize(path)
        return models.first { normalize($0.path) == wanted && $0.isChatPickable }
    }

    /// The media model at `path` and the pane it belongs to, if any.
    ///
    /// The sibling of `pickableModel` for the other half of the catalogue. Both
    /// return nil for the other's kind, so a row asks both and gets at most one
    /// answer — a media checkpoint is never chat-pickable and a chat model has
    /// no modality. Every on-disk row can then offer a Use, instead of Discover
    /// and the Media pane quietly ending at Delete the way My Models did (#228).
    static func mediaModel(atPath path: String?, in models: [LocalModel], rows: [ModelInfo] = []) -> (model: LocalModel, modality: MediaModality)? {
        guard let path, !path.isEmpty else { return nil }
        let wanted = normalize(path)
        guard let m = models.first(where: { normalize($0.path) == wanted && $0.isUsable }),
              let modality = MediaModality.of(modelType: m.mediaModelType, path: m.path, rows: rows) else { return nil }
        return (m, modality)
    }

    /// The build a shelf repo's split button uses: its only one on disk, unless
    /// that is already the selected model. Two builds leave the choice to the menu.
    static func shelfPrimaryUse(onDisk paths: [String], selected: String?) -> String? {
        guard paths.count == 1, let only = paths.first else { return nil }
        return selected.map(normalize) == normalize(only) ? nil : only
    }

    /// The decision checkpoint (d1, Clef) at `path`: My Models offers it a
    /// Use that opens Decisions, so Discover does too.
    static func decisionModel(atPath path: String?, in models: [LocalModel]) -> LocalModel? {
        guard let path, !path.isEmpty else { return nil }
        let wanted = normalize(path)
        return models.first { normalize($0.path) == wanted && $0.isUsable && $0.isDecisionPack }
    }

    private static func normalize(_ path: String) -> String {
        var p = (path as NSString).standardizingPath
        while p.count > 1, p.hasSuffix("/") { p.removeLast() }
        return p
    }

    /// Display order for the sidebar's My Models list. Mirrors the tray picker's
    /// sections (`StatusMenuView`), which is the point — the old "Downloaded"
    /// tab filtered to `.mlxServe` only and so never matched what you could
    /// actually select.
    static let sourceOrder: [LocalModelSource] = [.mlxServe, .lmStudio, .huggingFace, .mtplx, .osaurus, .custom]

    /// Heading for the broken-folder group. Names the two things it holds —
    /// folders that cannot load, and downloads that never finished.
    static let defectGroupTitle = "Incomplete & Orphaned"

    static func groupTitle(_ source: LocalModelSource) -> String {
        switch source {
        case .mlxServe:    return "Downloaded by MLX-Serve"
        case .lmStudio:    return "LM Studio Models"
        case .huggingFace: return "Hugging Face Cache"
        case .mtplx:       return LocalModelSource.mtplx.sectionTitle
        case .osaurus:     return LocalModelSource.osaurus.sectionTitle
        case .custom:      return "Custom Folder"
        }
    }

    /// Group by source in `sourceOrder`, applying the name filter first,
    /// sorting each bucket by `sort`, and dropping any bucket left empty.
    static func groupedBySource(_ models: [LocalModel], filter: String, sort: LocalModelSort = .nameAsc) -> [LocalModelGroup] {
        let needle = filter.trimmingCharacters(in: .whitespaces)
        let matching = needle.isEmpty
            ? models
            : models.filter { $0.name.localizedCaseInsensitiveContains(needle) }

        func ordered(_ items: [LocalModel]) -> [LocalModel] {
            switch sort {
            case .nameAsc:
                return items.sorted { $0.displayLabel.localizedCaseInsensitiveCompare($1.displayLabel) == .orderedAscending }
            case .nameDesc:
                return items.sorted { $0.displayLabel.localizedCaseInsensitiveCompare($1.displayLabel) == .orderedDescending }
            case .sizeDesc:
                return items.sorted {
                    if $0.sizeBytes != $1.sizeBytes { return $0.sizeBytes > $1.sizeBytes }
                    return $0.displayLabel.localizedCaseInsensitiveCompare($1.displayLabel) == .orderedAscending
                }
            case .sizeAsc:
                return items.sorted {
                    if $0.sizeBytes != $1.sizeBytes { return $0.sizeBytes < $1.sizeBytes }
                    return $0.displayLabel.localizedCaseInsensitiveCompare($1.displayLabel) == .orderedAscending
                }
            }
        }

        var out = sourceOrder.compactMap { source -> LocalModelGroup? in
            let bucket = matching.filter { $0.source == source && $0.defect == nil }
            return bucket.isEmpty ? nil : LocalModelGroup(source: source, models: ordered(bucket))
        }
        // Last: these are not what you came to pick, but they ARE the reason a
        // folder you do not recognise is sitting in your library.
        let broken = matching.filter { $0.defect != nil }
        if let first = broken.first {
            out.append(LocalModelGroup(source: first.source, models: ordered(broken), isDefectGroup: true))
        }
        return out
    }
}

/// Column sort order for My Models (within each source group).
enum LocalModelSort: Equatable {
    case nameAsc, nameDesc, sizeDesc, sizeAsc

    mutating func toggleModel() {
        self = (self == .nameAsc) ? .nameDesc : .nameAsc
    }

    mutating func toggleSize() {
        self = (self == .sizeDesc) ? .sizeAsc : .sizeDesc
    }

    var isName: Bool { self == .nameAsc || self == .nameDesc }
    var isSize: Bool { self == .sizeDesc || self == .sizeAsc }
    var ascending: Bool { self == .nameAsc || self == .sizeAsc }
}
