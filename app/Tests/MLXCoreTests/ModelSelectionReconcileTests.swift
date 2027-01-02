import XCTest
@testable import MLXCore

/// Pins `reconciledModelSelection`, the pure selection repair `refreshModels`
/// runs after every rescan. Live bug: with the models directory deleted, the
/// old repair only swapped to another pickable model — with ZERO left it kept
/// the dead path in UserDefaults, so every start site (autostart, the LAN
/// share/discover boot, the tray Start button) launched `--model <gone>` and
/// the server died instantly with FileNotFound.
final class ModelSelectionReconcileTests: XCTestCase {

    func testValidSelectionIsKept() {
        XCTAssertEqual(
            reconciledModelSelection(current: "/m/b", pickablePaths: ["/m/a", "/m/b"]),
            "/m/b")
    }

    func testDanglingSelectionSwapsToFirstPickable() {
        XCTAssertEqual(
            reconciledModelSelection(current: "/m/deleted", pickablePaths: ["/m/a", "/m/b"]),
            "/m/a")
    }

    /// The regression case: dangling selection and nothing pickable left must
    /// CLEAR the selection, never keep the dead path.
    func testDanglingSelectionWithNothingLeftClears() {
        XCTAssertEqual(
            reconciledModelSelection(current: "/m/deleted", pickablePaths: []),
            "")
    }

    func testEmptySelectionAutoPicksFirst() {
        XCTAssertEqual(
            reconciledModelSelection(current: "", pickablePaths: ["/m/a"]),
            "/m/a")
    }

    func testEmptySelectionWithNoModelsStaysEmpty() {
        XCTAssertEqual(
            reconciledModelSelection(current: "", pickablePaths: []),
            "")
    }
}

@MainActor
private final class SelectionServer: ServerManager {
    var starts: [String] = []
    var loads: [String] = []
    var duringLoad: (() -> Void)?

    override func stop() {}
    override func start(modelPath: String, options: ServerOptions) {
        starts.append(modelPath)
    }

    override func loadModel(id: String, setDefault: Bool = false, announce: Bool = true) async throws -> ModelInfo {
        loads.append(id)
        duringLoad?()
        throw URLError(.cannotLoadFromNetwork)
    }
}

extension ModelSelectionReconcileTests {
    @MainActor
    func testRepairOnlyUpdatesThePickWhileServerIsStartingOrRunning() async {
        _ = NSApplication.shared
        let defaults = UserDefaults.standard
        let saved = defaults.string(forKey: "selectedModelPath")
        defer { defaults.set(saved, forKey: "selectedModelPath") }
        let app = AppState(startServerAtLaunch: false)
        let server = SelectionServer()
        app.server = server
        app.selectedModelPath = "/m/gone"
        for (status, path) in [(ServerStatus.starting, "/m/a"), (.running, "/m/b")] {
            server.chatGLP = GLPVariant(path: app.selectedModelPath, id: app.selectedModelPath + "+glp")
            server.status = status
            app.localModels = [LocalModel(id: path, name: path, path: path, sizeFormatted: "1 GB",
                                          modelType: "llama", source: .mlxServe, kind: .base)]
            app.repairModelSelection()
            XCTAssertNil(server.chatGLP)
            XCTAssertEqual(app.selectedModelPath, path)
            XCTAssertEqual(defaults.string(forKey: "selectedModelPath"), path)
            XCTAssertTrue(server.starts.isEmpty)
            XCTAssertNil(app.loadingModelPath)
        }
        // A failed manual switch must not restart the server with a replacement auto-selected during loading.
        server.duringLoad = { [weak app] in app?.repairModelSelection() }
        let ready = await app.useModelAndAwaitReady(atPath: "/m/manual")
        XCTAssertFalse(ready)
        XCTAssertEqual(server.loads, ["/m/manual"])
        XCTAssertTrue(server.starts.isEmpty)
    }
}
