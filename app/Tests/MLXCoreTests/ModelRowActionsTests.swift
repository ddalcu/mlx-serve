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

    /// Recommended, Discover and Media rows represent models that may not be
    /// on this Mac yet: each must wire `RemoteModelContextMenu`, and that menu
    /// must offer only remote-safe actions (no local-folder items).
    func testRemoteModelRowsWireRemoteContextMenuWithoutLocalActions() throws {
        let src = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/Views/ModelBrowserView.swift")
        let text = try String(contentsOf: src, encoding: .utf8)

        func slice(from anchor: String, until endAnchor: String? = nil) -> String? {
            guard let start = text.range(of: anchor)?.lowerBound else { return nil }
            let tail = text[start...]
            if let endAnchor, let end = tail.range(of: endAnchor)?.lowerBound {
                return String(tail[..<end])
            }
            return String(tail)
        }

        // Pin the RemoteModelContextMenu definition and its contents.
        guard let menuBody = slice(from: "private struct RemoteModelContextMenu:", until: "private extension View") else {
            XCTFail("RemoteModelContextMenu modifier not found in ModelBrowserView.swift")
            return
        }
        for required in [".contentShape(Rectangle())", ".contextMenu",
                         "Model Details\\u{2026}", "Open on Hugging Face", "Copy Model ID",
                         "ModelCard.pageURL(repoId:"] {
            XCTAssertTrue(menuBody.contains(required),
                          "RemoteModelContextMenu is missing \(required)")
        }
        for forbidden in ["Show in Finder", "Copy Path", "Cancel Download", "Pause Download",
                          "Resume Download", "Delete", "Model Settings", "Use This Model"] {
            XCTAssertFalse(menuBody.contains(forbidden),
                           "RemoteModelContextMenu must not offer local-only action \(forbidden)")
        }

        // Pin all three remote row call sites.
        let rows: [(name: String, start: String, end: String)] = [
            ("RecommendedModelTableRow", "private struct RecommendedModelTableRow:", "private var memoryCell:"),
            ("MediaModelRow", "private struct MediaModelRow<Preset: MediaModelPreset>:", "private var actionControl:"),
            ("ModelBrowserRow", "private struct ModelBrowserRow:", "private var fitnessColor:")
        ]
        for row in rows {
            guard let body = slice(from: row.start, until: row.end) else {
                XCTFail("Could not locate \(row.name) body")
                continue
            }
            XCTAssertTrue(body.contains(".remoteModelContextMenu("),
                          "\(row.name) does not attach .remoteModelContextMenu")
        }
    }
}
