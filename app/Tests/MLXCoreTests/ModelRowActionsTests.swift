import XCTest
@testable import MLXCore

/// The three things a My Models row could never do: show you where the file
/// is, let you delete it when it lives in a folder you own through another
/// app, or offer any of it on right-click.
///
/// The row had exactly two controls — "Use", and either a trash or a mystery
/// badge. The badge was `externaldrive.badge.icloud`, which reads as "external
/// drive" or "cloud" and meant neither; clicking it did nothing because it was
/// an `Image`, not a `Button`. So for every model outside `~/.mlx-serve` the
/// row's answer to "where is this and how do I get rid of it" was a glyph.
final class ModelRowActionsTests: XCTestCase {

    private func model(source: LocalModelSource,
                       defect: ModelDefect? = nil,
                       quantFile: String? = nil) -> LocalModel {
        LocalModel(id: "\(source.rawValue):org/m", name: "org/m", path: "/tmp/root/org/m",
                   sizeFormatted: "1 GB", modelType: "qwen3", source: source, kind: .base,
                   quantFile: quantFile, defect: defect)
    }

    /// A row whose folder is still downloading shows that transfer, and never
    /// a trash: deleting files under a live download breaks it.
    func testADownloadingRowShowsItsTransferInsteadOfATrash() {
        var m = LocalModel(id: "mlxServe:ddalcu/Q-4bit", name: "ddalcu/Q-4bit",
                           path: "/Users/x/.mlx-serve/models/ddalcu/Q-4bit",
                           sizeFormatted: "4.8 GB", modelType: "qwen3_5", source: .mlxServe, kind: .base)
        m.isDownloading = true
        let live = DownloadManager.DownloadState(progress: 0.3, status: .downloading)
        let other = DownloadManager.DownloadState(progress: 0.9, status: .downloading)
        let found = ModelRowActions.transfer(for: m, in: ["ddalcu/Q-4bit": live, "ddalcu/Other": other])
        XCTAssertEqual(found?.repoId, "ddalcu/Q-4bit")
        XCTAssertEqual(found?.state.progress, 0.3)
        XCTAssertFalse(ModelRowActions.showsTrash(m, unlocked: true))
        XCTAssertFalse(ModelRowActions.showsLock(m, unlocked: false), "the slot holds the transfer")

        let done = DownloadManager.DownloadState(progress: 1, status: .completed)
        XCTAssertNil(ModelRowActions.transfer(for: m, in: ["ddalcu/Q-4bit": done]))
    }

    /// A resumed download writing via `destDirOverride` matches its exact folder on disk
    /// (and never falsely matches a sibling copy with the same repo name in another root).
    func testTransferMatchesExactDestDirWhenRecorded() {
        let homeCopy = LocalModel(id: "mlxServe:Jundot/Q", name: "Jundot/Q",
                                  path: "/Users/x/.mlx-serve/models/Jundot/Q",
                                  sizeFormatted: "4.6 GB", modelType: "qwen4_moe", source: .mlxServe, kind: .base,
                                  defect: .interruptedDownload)
        let extCopy = LocalModel(id: "custom:Jundot/Q", name: "Jundot/Q",
                                 path: "/Volumes/4TB/models/Jundot/Q",
                                 sizeFormatted: "4.6 GB", modelType: "qwen4_moe", source: .custom, kind: .base,
                                 defect: .interruptedDownload)
        let state = DownloadManager.DownloadState(progress: 0.2, status: .downloading, statusText: "Resuming…",
                                                  destDir: "/Users/x/.mlx-serve/models/Jundot/Q")
        XCTAssertEqual(ModelRowActions.transfer(for: homeCopy, in: ["Jundot/Q": state])?.repoId, "Jundot/Q")
        XCTAssertNil(ModelRowActions.transfer(for: extCopy, in: ["Jundot/Q": state]),
                     "exact destDir must not claim a different root's copy")
    }

    /// A GGUF folder is a shelf: only the quants a transfer is fetching show it, nested split shards included.
    func testAQuantRowShowsOnlyATransferOfItsOwnFile() {
        let repo = "/Users/x/.mlx-serve/models/org/m-GGUF"
        func row(_ file: String) -> LocalModel {
            LocalModel(id: "mlxServe:org/m-GGUF#\(file)", name: "org/m-GGUF", path: "\(repo)/\(file)",
                       sizeFormatted: "1 GB", modelType: "gguf", source: .mlxServe, kind: .base,
                       quantFile: (file as NSString).lastPathComponent)
        }
        let shards = ["Q4/m-Q4-00001-of-00002.gguf", "Q4/m-Q4-00002-of-00002.gguf"]
        let downloads = ["org/m-GGUF": DownloadManager.DownloadState(status: .downloading, destDir: repo, files: shards)]
        XCTAssertNotNil(ModelRowActions.transfer(for: row(shards[0]), in: downloads))
        XCTAssertNil(ModelRowActions.transfer(for: row("m-Q8_0.gguf"), in: downloads))
    }

    /// One transfer per repo: Resume on a sibling quant would do nothing while another downloads.
    func testResumeIsNotDrawnWhileTheRepoIsAlreadyDownloading() {
        let m = LocalModel(id: "mlxServe:org/m-GGUF#m-Q8_0.gguf", name: "org/m-GGUF",
                           path: "/Users/x/.mlx-serve/models/org/m-GGUF/m-Q8_0.gguf", sizeFormatted: "1 GB",
                           modelType: "gguf", source: .mlxServe, kind: .base, quantFile: "m-Q8_0.gguf",
                           defect: .interruptedDownload)
        let running = DownloadManager.DownloadState(status: .downloading)
        XCTAssertTrue(ModelRowActions.showsResume(m, downloads: ["org/other": running]))
        XCTAssertFalse(ModelRowActions.showsResume(m, downloads: ["org/m-GGUF": running]))
    }

    /// Our own tree: trash from the start, no lock to click.
    /// An unfinished download we own can be resumed from its row; a folder another tool owns, a complete
    /// model, a folder with no weights at all, or one still downloading cannot.
    func testOnlyAnUnfinishedDownloadWeOwnOffersResume() {
        XCTAssertTrue(ModelRowActions.showsResume(model(source: .mlxServe, defect: .interruptedDownload)))
        XCTAssertTrue(ModelRowActions.showsResume(model(source: .custom, defect: .missingShards)))
        XCTAssertFalse(ModelRowActions.showsResume(model(source: .mlxServe)))
        XCTAssertFalse(ModelRowActions.showsResume(model(source: .mlxServe, defect: .missingWeights)))
        XCTAssertFalse(ModelRowActions.showsResume(model(source: .lmStudio, defect: .interruptedDownload)))
        var live = model(source: .mlxServe, defect: .interruptedDownload)
        live.isDownloading = true
        XCTAssertFalse(ModelRowActions.showsResume(live))
    }

    func testAnOwnedModelNeedsNoUnlock() {
        let m = model(source: .mlxServe)
        XCTAssertTrue(ModelRowActions.showsTrash(m, unlocked: false))
        XCTAssertFalse(ModelRowActions.showsLock(m, unlocked: false))
    }

    /// A foreign tree starts locked — the caution is right, the dead end was not.
    func testAForeignModelStartsLockedAndUnlocksToATrash() {
        let m = model(source: .osaurus)
        XCTAssertTrue(ModelRowActions.showsLock(m, unlocked: false))
        XCTAssertFalse(ModelRowActions.showsTrash(m, unlocked: false))

        XCTAssertTrue(ModelRowActions.showsTrash(m, unlocked: true),
                      "unlocking must actually produce a trash, or the lock is the old dead badge")
        XCTAssertFalse(ModelRowActions.showsLock(m, unlocked: true))
    }

    /// Every locked row must say which app owns it. A lock you cannot explain
    /// is the mystery glyph again with a nicer shape.
    func testEveryLockedSourceExplainsItself() {
        for source in LocalModelSource.allCases where source != .mlxServe {
            let m = model(source: source)
            let help = ModelRowActions.lockHelp(m)
            XCTAssertFalse(help.isEmpty, "\(source) has no lock explanation")
            XCTAssertTrue(help.lowercased().contains("delete"),
                          "\(source)'s lock never says clicking it enables deleting: \(help)")
        }
    }

    /// A broken folder skips the lock entirely — it is junk, not someone's model.
    func testABrokenFolderIsTrashableWithoutUnlocking() {
        let m = model(source: .osaurus, defect: .missingWeights)
        XCTAssertTrue(ModelRowActions.showsTrash(m, unlocked: false))
        XCTAssertFalse(ModelRowActions.showsLock(m, unlocked: false))
    }

    /// Deleting into a foreign tree must name the PATH. "Delete org/m?" does not
    /// tell you which of four tools' copies is about to go.
    func testTheForeignDeleteConfirmationNamesTheFolder() {
        let m = model(source: .osaurus)
        XCTAssertTrue(ModelRowActions.deleteMessage(m).contains(m.path))
    }

    /// The HF cache is the one tree where deletion damages models we are not
    /// deleting: snapshots share blobs. It is still allowed — it is the user's
    /// disk — but the confirmation has to say so.
    func testTheHuggingFaceCacheWarnsAboutSharedBlobs() {
        let msg = ModelRowActions.deleteMessage(model(source: .huggingFace))
        XCTAssertTrue(msg.lowercased().contains("hugging face") || msg.lowercased().contains("cache"))
        XCTAssertTrue(msg.lowercased().contains("share") || msg.lowercased().contains("other models"))
    }

    /// A GGUF row is ONE quant. Deleting it must not promise its siblings.
    func testAQuantRowStillPromisesOnlyItself() {
        let msg = ModelRowActions.deleteMessage(model(source: .mlxServe, quantFile: "m-Q4_K_M.gguf"))
        XCTAssertTrue(msg.lowercased().contains("other quants"))
    }

    /// Reveal is the one action every row gets, including broken folders —
    /// especially those, since seeing the folder is how you confirm it is junk.
    func testRevealIsOfferedForEveryRow() {
        for source in LocalModelSource.allCases {
            XCTAssertFalse(ModelRowActions.revealHelp(model(source: source)).isEmpty)
        }
        XCTAssertFalse(ModelRowActions.revealHelp(model(source: .osaurus, defect: .missingWeights)).isEmpty)
    }

    /// The row is the only place these actions exist, so a control that is not
    /// wired into the view is a control the user does not have. Pins the four
    /// against the source, since none of them is reachable from a unit test.
    func testTheRowActuallyWiresEveryControl() throws {
        let src = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/Views/ModelBrowserView.swift")
        let text = try String(contentsOf: src, encoding: .utf8)
        for needle in ["activateFileViewerSelecting", ".contextMenu", "ModelRowActions.showsLock",
                       "ModelRowActions.showsTrash", "systemName: \"folder\"", "systemName: \"lock\"",
                       "Model Settings\\u{2026}", "ModelSettingsSheet("] {
            XCTAssertTrue(text.contains(needle), "the row never wires \(needle)")
        }
        XCTAssertFalse(text.contains("externaldrive.badge.icloud"),
                       "the mystery badge is back")
    }

    /// Recommended, Discover and Media rows offer the three remote-safe actions
    /// when a Hugging Face page URL can be formed, in menu order.
    func testRemoteActionsOfferDetailsHuggingFaceAndCopyId() {
        let card = ModelCardRequest(repoId: "mlx-community/Qwen3-4B-4bit", title: "Qwen3 4B")
        let actions = ModelRowActions.remoteActions(for: card)
        let expectedURL = ModelCard.pageURL(repoId: card.repoId)
        XCTAssertNotNil(expectedURL)
        XCTAssertEqual(actions, [
            .modelDetails(card),
            .openOnHuggingFace(expectedURL!),
            .copyModelId("mlx-community/Qwen3-4B-4bit")
        ])
    }

    /// When no Hugging Face URL can be formed, Open on Hugging Face is omitted
    /// while Model Details and Copy Model ID remain.
    func testRemoteActionsOmitHuggingFaceWhenPageURLIsNil() {
        let card = ModelCardRequest(repoId: "mlx-community/Qwen3-4B-4bit", title: "Qwen3 4B")
        let actions = ModelRowActions.remoteActions(for: card, pageURL: { _ in nil })
        XCTAssertEqual(actions, [
            .modelDetails(card),
            .copyModelId("mlx-community/Qwen3-4B-4bit")
        ])
    }

    /// Downloading or broken rows cannot be used, so Use is hidden for every
    /// kind (chat, decision, media) instead of squeezing the progress bar.
    func testUseKindIsNilWhileDownloadingOrBroken() {
        var chat = model(source: .mlxServe)
        XCTAssertEqual(ModelRowActions.useKind(for: chat, rows: []), .chat)
        chat.isDownloading = true
        XCTAssertNil(ModelRowActions.useKind(for: chat, rows: []))

        var media = LocalModel(id: "mlxServe:org/tts", name: "org/tts", path: "/tmp/root/org/tts",
                               sizeFormatted: "2.0 GB", modelType: "qwen3_tts", source: .mlxServe, kind: .base)
        XCTAssertEqual(ModelRowActions.useKind(for: media, rows: []), .media(.voice))
        XCTAssertNotNil(ModelBrowserUse.mediaModel(atPath: media.path, in: [media]))
        media.isDownloading = true
        XCTAssertNil(ModelRowActions.useKind(for: media, rows: []))
        XCTAssertNil(ModelBrowserUse.mediaModel(atPath: media.path, in: [media]))
        media.isDownloading = false
        media.defect = .interruptedDownload
        XCTAssertNil(ModelRowActions.useKind(for: media, rows: []))
        XCTAssertNil(ModelBrowserUse.mediaModel(atPath: media.path, in: [media]))

        var decision = LocalModel(id: "mlxServe:org/d1", name: "org/d1", path: "/tmp/root/org/d1",
                                  sizeFormatted: "1.0 GB", modelType: "qwen3", source: .mlxServe,
                                  kind: .base, servedModality: "decisions")
        XCTAssertEqual(ModelRowActions.useKind(for: decision, rows: []), .decision)
        XCTAssertNotNil(ModelBrowserUse.decisionModel(atPath: decision.path, in: [decision]))
        decision.isDownloading = true
        XCTAssertNil(ModelRowActions.useKind(for: decision, rows: []))
        XCTAssertNil(ModelBrowserUse.decisionModel(atPath: decision.path, in: [decision]))
        decision.isDownloading = false
        decision.defect = .missingShards
        XCTAssertNil(ModelRowActions.useKind(for: decision, rows: []))
        XCTAssertNil(ModelBrowserUse.decisionModel(atPath: decision.path, in: [decision]))
    }
}
