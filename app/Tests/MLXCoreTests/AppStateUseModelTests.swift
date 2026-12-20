import XCTest
@testable import MLXCore

/// Pins the pure decision behind `AppState.useModelAndAwaitReady` — the
/// Model Browser's "Use" button now starts/switches the server AND waits for
/// it to actually be serving before opening the Chat window, instead of just
/// setting `selectedModelPath` and leaving the user to press Start Server
/// themselves. The branch (start explicitly vs. await the `didSet`'s
/// fire-and-forget hot-switch/restart) is the part worth pinning without a
/// real `ServerManager`.
final class AppStateUseModelTests: XCTestCase {

    private let a = "/Users/me/.mlx-serve/models/org/a"
    private let b = "/Users/me/.mlx-serve/models/org/b"

    private func row(_ name: String, loaded: Bool, state: String? = nil, lanPeer: String? = nil) -> ModelInfo {
        ModelInfo(name: name, quantBits: 4, layers: 1, hiddenSize: 1, vocabSize: 1, contextLength: 1,
                  modelMaxTokens: 1, loaded: loaded, state: state ?? (loaded ? "ready" : "unloaded"), lanPeer: lanPeer)
    }

    /// `selectedModelPath`'s `didSet` is a no-op against the server for
    /// `.stopped`/`.error` — the caller must start the server itself.
    func testStoppedOrErrorStartsExplicitly() {
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .stopped, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: ""), .startExplicitly)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .error("boom"), selectedBefore: a, targetPath: b, rows: [], launchedModelPath: ""), .startExplicitly)
    }

    /// Changing `selectedModelPath` while `.running`/`.starting` triggers a
    /// hot-switch or restart inside `didSet`, so the caller only waits for it.
    func testDifferentSelectionWhileRunningOrStartingAwaitsThePendingSwitch() {
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: b, rows: [row("org/b", loaded: false)], launchedModelPath: ""), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .starting, selectedBefore: a, targetPath: b, rows: [], launchedModelPath: ""), .awaitPendingSwitch)
    }

    /// Clicking Use on the already-selected model when the server is running
    /// headless, unloaded, or evicted must hot-load it because `didSet` skips
    /// when `oldValue == selectedModelPath`.
    func testSameSelectionUnloadedOnRunningServerHotLoads() {
        // Headless server or unloaded/evicted model row.
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: false)], launchedModelPath: ""), .hotLoad)
        // Another client loaded B and evicted A.
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: false), row("org/b", loaded: true)], launchedModelPath: ""), .hotLoad)
        // Only a LAN peer has the model loaded, not the local server.
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: false), row("org/a", loaded: true, lanPeer: "peer")], launchedModelPath: ""), .hotLoad)
        // Headless server before the first `/v1/models` refresh lands.
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: ""), .hotLoad)
    }

    /// Clicking Use on the already-selected model when it is already resident
    /// or mid-load does not re-trigger a load.
    func testSameSelectionAlreadyLoadedOrLoadingDoesNotReload() {
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: true)], launchedModelPath: ""), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: false, state: "loading")], launchedModelPath: ""), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: a), .awaitPendingSwitch)
        // An in-flight app-initiated hot-load keeps `rows` unloaded until completion.
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: a, targetPath: a, rows: [row("org/a", loaded: false)], launchedModelPath: "", loadingModelPath: a), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .starting, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: "", loadingModelPath: a), .awaitPendingSwitch)
    }

    /// GGUF quant files match their repo folder's server row (root or quant subfolder).
    func testSameSelectionGgufQuantResolvesRepoRow() {
        let rootQuant = "/m/Qwen/Qwen-GGUF/q4_k_m.gguf"
        let subQuant = "/m/Qwen/Qwen-GGUF/Q8_0/q8_0.gguf"
        let unloaded = [row("Qwen/Qwen-GGUF", loaded: false)]
        let loaded = [row("Qwen/Qwen-GGUF", loaded: true)]
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: rootQuant, targetPath: rootQuant, rows: unloaded, launchedModelPath: ""), .hotLoad)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: subQuant, targetPath: subQuant, rows: unloaded, launchedModelPath: ""), .hotLoad)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .running, selectedBefore: subQuant, targetPath: subQuant, rows: loaded, launchedModelPath: ""), .awaitPendingSwitch)
    }

    /// While starting headless (or booting a different model), clicking Use on
    /// the already-selected model must hot-load once ready; if already booting
    /// that exact model, just await it.
    func testSameSelectionWhileStartingHotLoadsOnlyWhenBootingWithoutTarget() {
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .starting, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: ""), .hotLoad)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .starting, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: b), .hotLoad)
        XCTAssertEqual(AppState.useModelStartAction(forStatusBefore: .starting, selectedBefore: a, targetPath: a, rows: [], launchedModelPath: a), .awaitPendingSwitch)
    }

    /// After awaiting a `.starting` boot, re-decision aborts if the server is
    /// no longer running or a newer pick / LAN selection took over, and avoids
    /// double-loading when the target is already resident or loading.
    func testPostBootActionReEvaluatesRacesAfterStartingBoot() {
        XCTAssertEqual(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [row("org/a", loaded: false)], launchedModelPath: "", loadingModelPath: nil), .hotLoad)
        XCTAssertNil(AppState.useModelPostBootAction(status: .running, selectedPath: b, targetPath: a, lanChatModelId: nil, rows: [row("org/a", loaded: false)], launchedModelPath: "", loadingModelPath: nil))
        XCTAssertNil(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: "qwen@studio", rows: [row("org/a", loaded: false)], launchedModelPath: "", loadingModelPath: nil))
        XCTAssertNil(AppState.useModelPostBootAction(status: .stopped, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [], launchedModelPath: "", loadingModelPath: nil))
        XCTAssertNil(AppState.useModelPostBootAction(status: .error("boom"), selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [], launchedModelPath: "", loadingModelPath: nil))
        XCTAssertNil(AppState.useModelPostBootAction(status: .starting, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [], launchedModelPath: "", loadingModelPath: nil))
        XCTAssertEqual(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [row("org/a", loaded: true)], launchedModelPath: "", loadingModelPath: nil), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [row("org/a", loaded: false, state: "loading")], launchedModelPath: "", loadingModelPath: nil), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [row("org/a", loaded: false)], launchedModelPath: "", loadingModelPath: a), .awaitPendingSwitch)
        XCTAssertEqual(AppState.useModelPostBootAction(status: .running, selectedPath: a, targetPath: a, lanChatModelId: nil, rows: [], launchedModelPath: a, loadingModelPath: nil), .awaitPendingSwitch)
    }

    /// The `didSet`'s own decision: a RUNNING server is hot-switched in place —
    /// no restart. The id it loads must be the model's ABSOLUTE PATH: registry
    /// ids are two-level `org/name`, so a dir basename 404s (register-by-path
    /// resolves either shape). The old `hotSwitchEnabled` gate is gone — it
    /// shipped default-off with no UI, so every picker change restarted the
    /// server for everyone, forever.
    func testRunningHotSwitchesInPlaceWithTheAbsolutePath() {
        let path = "/Users/me/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit"
        XCTAssertEqual(AppState.modelSwitchAction(forStatus: .running, path: path),
                       .hotSwitch(id: path))
    }

    /// Mid-boot the process is still loading the OLD pick — restart with the
    /// new one. Stopped/error stays untouched: explicit starts
    /// (`useModelAndAwaitReady`, the launch gate) own that.
    func testStartingRestartsAndStoppedIsLeftAlone() {
        XCTAssertEqual(AppState.modelSwitchAction(forStatus: .starting, path: "/x"), .restart)
        XCTAssertEqual(AppState.modelSwitchAction(forStatus: .stopped, path: "/x"), .leaveStopped)
        XCTAssertEqual(AppState.modelSwitchAction(forStatus: .error("boom"), path: "/x"), .leaveStopped)
    }
}
