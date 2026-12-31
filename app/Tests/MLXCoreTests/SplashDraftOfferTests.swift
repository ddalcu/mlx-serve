import XCTest
@testable import MLXCore

/// A `/v1/models` row carrying `splash_draft` asks the user, once, whether to download that draft.
@MainActor
final class SplashDraftOfferTests: XCTestCase {
    private let offer = SplashDraftOffer(repo: "incoai/Qwen4-35B-A3B-DFlash2",
                                         license: "Apache 2.0: commercial use allowed", bytes: 790_630_903)
    private var saved: Any?

    override func setUp() async throws {
        _ = NSApplication.shared   // AppState's deferred launch reads NSApp, which a test that awaits reaches
        saved = UserDefaults.standard.object(forKey: AppState.declinedSplashDraftsKey)
        UserDefaults.standard.removeObject(forKey: AppState.declinedSplashDraftsKey)
    }

    override func tearDown() async throws {
        UserDefaults.standard.set(saved, forKey: AppState.declinedSplashDraftsKey)
    }

    private func row(_ name: String, loaded: Bool = true, lan: String? = nil, offered: Bool = true) -> ModelInfo {
        var m = ModelInfo(name: name, quantBits: 4, layers: 0, hiddenSize: 0, vocabSize: 0,
                          contextLength: 0, modelMaxTokens: 0)
        m.loaded = loaded
        m.lanPeer = lan
        m.splashDraft = offered ? offer : nil
        return m
    }

    func testTheRowFieldIsParsed() {
        let parsed = APIClient.parseModelInfo(["id": "a", "splash_draft": [
            "repo": offer.repo, "license": offer.license, "bytes": offer.bytes]])
        XCTAssertEqual(parsed.splashDraft, offer)
        XCTAssertNil(APIClient.parseModelInfo(["id": "a"]).splashDraft)
    }

    func testAsksOnlyAboutAResidentLocalModelThatLacksTheDraft() {
        let rows = [row("unloaded", loaded: false), row("peer@mac", lan: "mac"), row("on-splash", offered: false),
                    row("first"), row("second")]
        XCTAssertEqual(SplashDraftOffer.row(toAskAbout: rows, skipping: [])?.name, "first")
        XCTAssertEqual(SplashDraftOffer.row(toAskAbout: rows, skipping: ["first"])?.name, "second")
        XCTAssertNil(SplashDraftOffer.row(toAskAbout: rows, skipping: ["first", "second"]))
    }

    func testThePromptNamesTheDraftItsSizeAndItsLicense() {
        let body = offer.prompt(model: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp").body
        XCTAssertTrue(body.contains(offer.repo), body)
        XCTAssertTrue(body.contains("0.8 GB"), body)
        XCTAssertTrue(body.contains(offer.license), body)
        XCTAssertTrue(body.contains("MLX"), body)
    }

    func testKeepMLXIsRememberedPerModel() {
        var asked: [String] = []
        for _ in 0..<2 {
            // A new AppState is a new launch.
            let appState = AppState(startServerAtLaunch: false)
            appState.askForSplashDraft = { name, _ in asked.append(name); return false }
            appState.fetchSplashDraft = { _, _ in XCTFail("downloaded a declined draft") }
            appState.offerSplashDraft(rows: [row("q4")])
            appState.offerSplashDraft(rows: [row("q4")])
        }
        XCTAssertEqual(asked, ["q4"])
        let appState = AppState(startServerAtLaunch: false)
        appState.askForSplashDraft = { name, _ in asked.append(name); return false }
        appState.offerSplashDraft(rows: [row("q4"), row("another")])
        XCTAssertEqual(asked, ["q4", "another"])
    }

    func testDownloadFetchesTheDraftOnce() {
        var asked = 0
        var fetched: [DrafterGem] = []
        let appState = AppState(startServerAtLaunch: false)
        appState.askForSplashDraft = { _, _ in asked += 1; return true }
        appState.fetchSplashDraft = { gem, _ in fetched.append(gem) }
        appState.offerSplashDraft(rows: [row("q4")])
        appState.offerSplashDraft(rows: [row("q4")])
        XCTAssertEqual(asked, 1)
        XCTAssertEqual(fetched, [offer.gem])
        XCTAssertEqual(fetched.first?.repo, offer.repo)
        XCTAssertNil(fetched.first?.subfolder, "a subfolder gem would be written into the model's own folder")
        XCTAssertNil(UserDefaults.standard.stringArray(forKey: AppState.declinedSplashDraftsKey))
    }

    func testAPublishedRowAsks() async {
        let appState = AppState(startServerAtLaunch: false)
        let asked = expectation(description: "asked")
        appState.askForSplashDraft = { _, _ in asked.fulfill(); return false }
        appState.server.allModels = [row("q4")]
        await fulfillment(of: [asked], timeout: 5)
    }

    func testTheReloadAfterADownloadFollowsModelSettings() {
        let appState = AppState(startServerAtLaunch: false)
        appState.askForSplashDraft = { _, _ in false }
        appState.server.allModels = [row("test-org/q4")]
        XCTAssertEqual(appState.splashReload("test-org/q4").plan, .saveOnly, "no server, nothing to reload")
        appState.server.status = .running
        appState.server.currentModelPath = "/elsewhere"
        XCTAssertEqual(appState.splashReload("test-org/q4").plan, .reload)
        appState.server.currentModelPath = appState.splashReload("test-org/q4").path
        XCTAssertEqual(appState.splashReload("test-org/q4").plan, .restart)
        appState.server.allModels = [row("test-org/q4", loaded: false)]
        XCTAssertEqual(appState.splashReload("test-org/q4").plan, .saveOnly, "its next load picks Splash up")
        appState.server.status = .stopped
    }
}
