import XCTest
@testable import MLXCore

/// The two first-run decisions (`LaunchDecision`, `ChatGateState`) plus the
/// copy on the shared starter card. Everything here is the pure seam under a
/// surface that is otherwise untestable — an `NSHostingView` outside the Scene
/// graph, and a sheet over a window.
final class FirstRunFlowTests: XCTestCase {

    // MARK: - Leaving the welcome window

    /// Live dead end: "Browse all models" dismissed the welcome window and
    /// opened ONLY the Model Browser. Close that browser — or download a model
    /// without noticing its "Use" button — and the user is left with an empty
    /// desktop and an app that lives in the menu bar, with no way back to the
    /// window they came from (it's `.floating` and already closed). The welcome
    /// screen exists to end in a working chat; EVERY way out of it must open
    /// one.
    func testEveryWelcomeExitOpensChat() {
        for exit in WelcomeExit.allCases {
            XCTAssertTrue(exit.opensChat, """
                \(exit) leaves the welcome window without opening Chat — the \
                dead end this enum exists to make impossible.
                """)
        }
    }

    /// Browse is the only exit that also opens the browser, and it opens chat
    /// UNDERNEATH it — so closing the browser lands on a composer.
    func testBrowseExitOpensTheModelBrowserOverChat() {
        XCTAssertTrue(WelcomeExit.browseModels.opensModelBrowser)
        XCTAssertTrue(WelcomeExit.browseModels.opensChat)
        XCTAssertFalse(WelcomeExit.startChatting.opensModelBrowser)
        XCTAssertFalse(WelcomeExit.useModel.opensModelBrowser)
    }

    /// A route that dismissed the window without dismissing it is the other
    /// half of the same bug: the welcome floats above every other window, so a
    /// chat opened behind a welcome that stayed up is invisible.
    func testEveryWelcomeExitClosesTheWindow() {
        for exit in WelcomeExit.allCases {
            XCTAssertTrue(exit.closesWelcome, """
                \(exit) leaves the welcome window on screen — it is a \
                .floating window, so whatever it opens renders behind it.
                """)
        }
    }

    private func model(_ name: String, type: String = "gemma4_text", kind: ModelKind = .base) -> LocalModel {
        LocalModel(
            id: name,
            name: name,
            path: "/tmp/\(name)",
            sizeFormatted: "1 GB",
            modelType: type,
            source: .mlxServe,
            kind: kind
        )
    }

    // MARK: - LaunchDecision

    /// Nothing hidden (key absent) shows the welcome on every launch, in both model states.
    func testLaunchShowsWelcomeWhenNothingIsHidden() {
        XCTAssertEqual(LaunchDecision.resolve(hiddenForVersion: nil, currentVersion: "26.11.4", hasChatModels: true), .showWelcome)
        XCTAssertEqual(LaunchDecision.resolve(hiddenForVersion: nil, currentVersion: "26.11.4", hasChatModels: false), .showWelcome)
    }

    /// Hidden for the running release means it, in BOTH model states: the chat gate covers the
    /// no-model case with the same starter card.
    func testHiddenForThisReleaseOpensChatEvenWithNoModels() {
        XCTAssertEqual(LaunchDecision.resolve(hiddenForVersion: "26.11.4", currentVersion: "26.11.4", hasChatModels: true), .openChat)
        XCTAssertEqual(LaunchDecision.resolve(hiddenForVersion: "26.11.4", currentVersion: "26.11.4", hasChatModels: false), .openChat)
    }

    /// The checkbox hides one release: the next one shows the welcome (and its notes) again.
    func testTheNextReleaseShowsTheWelcomeAgain() {
        XCTAssertEqual(LaunchDecision.resolve(hiddenForVersion: "26.11.3", currentVersion: "26.11.4", hasChatModels: true), .showWelcome)
    }

    // MARK: - ChatGateState

    /// Mid-download the card's own Cancel stops the transfer, so the sheet's
    /// button (which only closes the window) must not also say Cancel.
    func testGateDismissNeverSharesTheCardsCancelLabelWhileDownloading() {
        XCTAssertEqual(ChatGateState.downloading(progress: 0.25).dismissLabel, "Close")
        XCTAssertEqual(ChatGateState.needsModel.dismissLabel, "Cancel")
    }

    func testGateHiddenWhenAChatModelExists() {
        let state = ChatGateState.resolve(localModels: [model("gemma-4-e4b")], activeDownload: nil)
        XCTAssertEqual(state, .hidden)
        XCTAssertFalse(state.isBlocking)
    }

    func testGateBlocksWithNothingDownloaded() {
        let state = ChatGateState.resolve(localModels: [], activeDownload: nil)
        XCTAssertEqual(state, .needsModel)
        XCTAssertTrue(state.isBlocking)
    }

    /// Models present but none chat-capable — someone whose only download is an
    /// image backend has a full models folder and still can't send a message.
    func testGateBlocksWhenOnlyNonChatModelsExist() {
        let media = model("Krea-2-Turbo", type: "krea")
        let drafter = model("gemma-4-12B-it-assistant", kind: .drafter)
        XCTAssertFalse(media.isChatPickable)
        XCTAssertFalse(drafter.isChatPickable)
        XCTAssertEqual(ChatGateState.resolve(localModels: [media, drafter], activeDownload: nil), .needsModel)
    }

    func testGateReportsTheTransferWhileItRuns() {
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: 0.42),
                       .downloading(progress: 0.42))
    }

    /// Progress is clamped — a transfer whose reported total is briefly wrong
    /// must not drive a bar past the end of its track.
    func testGateClampsProgress() {
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: 1.8), .downloading(progress: 1))
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: -0.5), .downloading(progress: 0))
    }

    /// A usable model wins over an in-flight transfer: downloading a SECOND
    /// model must never block a chat the user can already have.
    func testAnExistingModelBeatsAnInFlightDownload() {
        XCTAssertEqual(ChatGateState.resolve(localModels: [model("gemma-4-e4b")], activeDownload: 0.1),
                       .hidden)
    }

    /// A Mac with nothing downloaded can still chat on a peer's model — the
    /// tray already counts those (`trayHasNoUsableModels`), and a gate that
    /// didn't would lock the user out of a conversation they can have.
    func testALanPeersChatModelIsEnoughToNotBlock() {
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: nil, lanChatModelCount: 1),
                       .hidden)
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: 0.5, lanChatModelCount: 2),
                       .hidden)
        // No peers is the default, so the plain two-argument call still blocks.
        XCTAssertEqual(ChatGateState.resolve(localModels: [], activeDownload: nil, lanChatModelCount: 0),
                       .needsModel)
    }

    // MARK: - Starter card copy

    /// Every tier the RAM bands can produce gets a real lead sentence — never
    /// the generic fallback, which exists only so an unlisted pick can't render
    /// an empty line.
    func testEveryStarterTierHasItsOwnLeadSentence() {
        let GiB: UInt64 = 1_073_741_824
        for bytes: UInt64 in [8 * GiB, 16 * GiB, 32 * GiB, 128 * GiB] {
            let pick = RecommendedModelPick.starterPick(memory: SystemMemoryInfo(totalBytes: bytes, usableBytes: bytes / 4 * 3))
            let lead = RecommendedStarterCard.lead(for: pick)
            XCTAssertFalse(lead.hasPrefix("A local AI assistant"), "\(pick.id) fell through to the fallback lead")
            // Leads with WHAT it is, then the size — never the catalog's
            // comparative tagline, which means nothing on a one-model card.
            XCTAssertTrue(lead.contains(" · "), lead)
            XCTAssertFalse(lead.contains(pick.tagline), lead)
        }
    }

    func testStarterLeadNamesTheDownloadSize() {
        XCTAssertEqual(RecommendedStarterCard.lead(for: .lfm3_1_7b), "A fast, capable assistant · 1.9 GB")
    }

    /// A partial transfer says Resume, not Download — a user who quit mid-pull
    /// is not starting over, and telling them they are invites a cancel.
    func testStarterActionTitleFollowsTheTransferState() {
        XCTAssertEqual(RecommendedStarterCard.actionTitle(hasPartial: false, failed: false), "Download")
        XCTAssertEqual(RecommendedStarterCard.actionTitle(hasPartial: true, failed: false), "Resume Download")
        XCTAssertEqual(RecommendedStarterCard.actionTitle(hasPartial: true, failed: true), "Resume Download")
        XCTAssertEqual(RecommendedStarterCard.actionTitle(hasPartial: false, failed: true), "Try Again")
    }
}
