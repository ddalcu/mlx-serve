import Foundation

/// What a My Models row lets you DO, as pure functions the row reads.
///
/// The row shipped with two controls: "Use", and — depending on where the file
/// lived — either a trash or `externaldrive.badge.icloud`, a glyph that reads
/// as "external drive" or "cloud" and meant neither. It was an `Image`, not a
/// `Button`, so clicking it did nothing. For every model outside
/// `~/.mlx-serve/models` that glyph WAS the row's entire answer to "where is
/// this file and how do I get rid of it".
///
/// Three answers now, and the logic lives here rather than inside the view so
/// it can be tested:
///
/// * **Reveal** — every row, no exceptions. Six other panes already had it;
///   this one, the only pane that is ABOUT files on disk, did not.
/// * **Lock, then trash** — a foreign tree still starts locked, because
///   deleting another app's working model by accident is worth one click of
///   friction. But the lock is now the click that removes the friction, not a
///   wall: these are all apps the user runs, on the user's disk.
/// * **Right-click** — the same actions, where people look for them.
enum ModelRowActions {

    /// Which "Use" action a My Models row offers. Downloading or broken folders
    /// cannot be loaded, so they hide Use (keeping the progress bar and transfer
    /// controls from being squeezed inside `localActionsWidth`).
    enum UseKind: Equatable {
        case chat
        case decision
        case media(MediaModality)
    }

    static func useKind(for model: LocalModel, rows: [ModelInfo]) -> UseKind? {
        if model.isChatPickable { return .chat }
        guard model.isUsable else { return nil }
        if model.isDecisionPack { return .decision }
        if let modality = MediaModality.of(modelType: model.mediaModelType, path: model.path, rows: rows) {
            return .media(modality)
        }
        return nil
    }

    /// True when the trash is offered right now. A broken folder never needs
    /// unlocking: it is junk, not somebody's model (see `ModelDefect`).
    static func showsTrash(_ model: LocalModel, unlocked: Bool) -> Bool {
        !model.isDownloading && (model.isDeletable || unlocked)
    }

    /// True when the row offers Resume: an unfinished download in a folder we write to.
    static func showsResume(_ model: LocalModel,
                            downloads: [String: DownloadManager.DownloadState] = [:]) -> Bool {
        !model.isDownloading && [.interruptedDownload, .missingShards].contains(model.defect)
            && [.mlxServe, .custom].contains(model.source)
            // One transfer per repo: `resume` does nothing while another quant of it downloads.
            && !downloads.contains { $0.value.status == .downloading && ChatModelPill.isTransfer(of: $0.key, for: model.path) }
    }

    /// The live transfer filling this row's folder, matched by its actual destination
    /// directory when recorded (covers `destDirOverride` and multi-variant subfolders),
    /// else by repo id (`ChatModelPill.isTransfer`). A GGUF folder is a shelf, so there
    /// the transfer must be fetching the row's own file.
    static func transfer(for model: LocalModel,
                         in downloads: [String: DownloadManager.DownloadState])
        -> (repoId: String, state: DownloadManager.DownloadState)? {
        let path = (model.path as NSString).standardizingPath
        let modelDir = model.quantFile == nil ? path : (path as NSString).deletingLastPathComponent
        return downloads
            .filter { repoId, state in
                guard state.status == .downloading else { return false }
                if let dest = state.destDir {
                    if let files = state.files {
                        return files.contains { ((dest as NSString).appendingPathComponent($0) as NSString).standardizingPath == path }
                    }
                    return (dest as NSString).standardizingPath == modelDir
                }
                return ChatModelPill.isTransfer(of: repoId, for: model.path)
            }
            .min { $0.key < $1.key }
            .map { ($0.key, $0.value) }
    }

    /// True when the row shows a lock instead. Mutually exclusive with the
    /// trash — they occupy the same slot, and a row showing both is a row where
    /// one of them is lying.
    static func showsLock(_ model: LocalModel, unlocked: Bool) -> Bool {
        !model.isDownloading && !showsTrash(model, unlocked: unlocked)
    }

    /// Tooltip for the lock. Names the owning app AND says what clicking does —
    /// a lock that cannot explain itself is the mystery glyph in a nicer shape.
    static func lockHelp(_ model: LocalModel) -> String {
        // Phrased per source rather than by slotting a name into one template:
        // "a folder you added" is not a possessive, and the first version of
        // this read "a folder you added's folder".
        let where_: String
        switch model.source {
        case .mlxServe: where_ = "in MLX-Serve\u{2019}s own models folder"
        case .lmStudio: where_ = "in LM Studio\u{2019}s models folder"
        case .huggingFace: where_ = "in the Hugging Face cache, where models share files"
        case .mtplx: where_ = "in MTPLX\u{2019}s models folder"
        case .osaurus: where_ = "in Osaurus\u{2019}s models folder"
        case .custom: where_ = "in a custom folder you added"
        }
        return L10n.format("This model is %@. Click to unlock and delete it.", L10n.text(where_))
    }

    /// Confirmation text. A foreign row names the PATH, because "Delete org/m?"
    /// does not say which of four tools' copies is about to go.
    static func deleteMessage(_ model: LocalModel) -> String {
        // Producer-side formats: the row renders this verbatim, so the key has
        // to be completed here rather than looked up afterwards.
        if let defect = model.defect {
            return L10n.format("%@\n\nDelete %@?", L10n.text(defect.explanation), model.path)
        }
        if model.quantFile != nil {
            return L10n.format("Delete %@? Other quants of this model stay on disk.", model.displayLabel)
        }
        switch model.source {
        case .mlxServe:
            return L10n.format("Delete %@? This will remove all downloaded files.", model.name)
        case .huggingFace:
            // The one tree where deleting damages models we are NOT deleting:
            // snapshots hard-link shared blobs. Allowed — it is the user's disk
            // — but never silently.
            return L10n.format("""
            This is in the Hugging Face cache, where models share downloaded files. \
            Deleting it can break other models that share the same files.

            Delete %@?
            """, model.path)
        default:
            return L10n.format("This is in another app\u{2019}s models folder.\n\nDelete %@?", model.path)
        }
    }

    /// Tooltip for Reveal. Offered on every row including broken folders —
    /// especially those, since opening the folder is how you confirm it is junk.
    static func revealHelp(_ model: LocalModel) -> String {
        model.quantFile != nil ? "Show this quant in Finder" : "Show in Finder"
    }

    /// Actions offered in the right-click menu of a row whose model may not be
    /// on this Mac yet (Recommended, Discover, Media): no local-folder items.
    enum RemoteAction: Hashable {
        case modelDetails(ModelCardRequest)
        case openOnHuggingFace(URL)
        case copyModelId(String)
    }

    static func remoteActions(for card: ModelCardRequest,
                              pageURL: (String) -> URL? = ModelCard.pageURL) -> [RemoteAction] {
        var actions: [RemoteAction] = [.modelDetails(card)]
        if let url = pageURL(card.repoId) {
            actions.append(.openOnHuggingFace(url))
        }
        actions.append(.copyModelId(card.repoId))
        return actions
    }
}
