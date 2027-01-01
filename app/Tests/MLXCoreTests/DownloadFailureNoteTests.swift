import XCTest
import SwiftUI
@testable import MLXCore

/// Every place that reports a failed download shows its reason and can put it away.
@MainActor
final class DownloadFailureNoteTests: XCTestCase {
    private var root: String!
    private var savedSession: URLSession!
    private var manager: DownloadManager!
    private var app: AppState!

    override func setUp() async throws {
        root = NSTemporaryDirectory() + "mlx-serve-note-\(UUID().uuidString)"
        savedSession = DownloadSession.shared
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HuggingFaceStubProtocol.self]
        DownloadSession.shared = URLSession(configuration: config)
        HuggingFaceStubProtocol.reset()
        manager = DownloadManager(modelsRoot: root)
        // SwiftUI builds its accessibility tree only once a client asks for it.
        NSApplication.shared.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
        app = AppState(startServerAtLaunch: false)
        // The app's own model scan must read the test folder, not this Mac's library.
        app.downloads = manager
    }

    override func tearDown() async throws {
        DownloadSession.shared.invalidateAndCancel()
        DownloadSession.shared = savedSession
        try? FileManager.default.removeItem(atPath: root)
    }

    func testBundleBarDismissesTheComponentThatFailed() throws {
        let bundle = MediaBundle(id: "test:bundle", displayName: "test",
                                 components: ["acme/video", "acme/encoder"].map {
                                     MediaComponent(repo: $0, selection: .chatDefault, readyMarkers: ["config.json"])
                                 }, sizeEstimateGB: 0)
        let partial = try writePartial("acme/encoder")
        fail("acme/encoder")
        fail("acme/bystander")

        try dismiss(in: BundleDownloadBar(bundle: bundle))

        XCTAssertNil(manager.downloads["acme/encoder"])
        XCTAssertNotNil(manager.downloads["acme/bystander"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    func testMenuBarRowDismissesItsFailure() throws {
        let partial = try writePartial("acme/tray")
        fail("acme/tray")

        try dismiss(in: ModelDownloadRow(option: GemmaModelOption(id: "t", displayName: "Tray", repoId: "acme/tray",
                                                                  sizeEstimate: "1 GB")))

        XCTAssertNil(manager.downloads["acme/tray"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    func testStarterCardDismissesItsFailure() throws {
        let pick = RecommendedModelPick.lfm3_1_7b
        let partial = try writePartial(pick.repoId)
        fail(pick.repoId)

        try dismiss(in: RecommendedStarterCard(pick: pick))

        XCTAssertNil(manager.downloads[pick.repoId])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    func testDiscoverGgufRowShowsAndDismissesItsFailure() throws {
        var model = hfModel("acme/shelf-GGUF")
        model.hasGgufFiles = true
        try assertDiscoverRowDismisses(model)
    }

    func testDiscoverMlxVariantRowShowsAndDismissesItsFailure() throws {
        var model = hfModel("acme/shelf-MLX")
        model.mlxVariants = [MlxVariant(folder: "4bit", label: "4-bit", sizeBytes: 1)]
        try assertDiscoverRowDismisses(model)
    }

    func testLFM3VoiceSettingsDismissesItsFailure() throws {
        let engine = app.serverOptions.voiceEngine
        defer { app.serverOptions.voiceEngine = engine }
        app.serverOptions.voiceEngine = .lfm3
        let partial = try writePartial(LFM3Voice.repo)
        fail(LFM3Voice.repo)
        let section = VStack { VoiceCloneSectionContent() }.environmentObject(SettingsFormState())
        let shown = try texts(in: section)
        XCTAssertTrue(shown.contains("Download"), "\(shown)")

        try dismiss(in: section)

        XCTAssertNil(manager.downloads[LFM3Voice.repo])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    func testPluginModelDismissesItsFailure() throws {
        let repo = "acme/plugin-pack"
        let partial = try writePartial(repo)
        let dir = (partial as NSString).deletingLastPathComponent
        try Data("{}".utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))
        let isOnDisk = ServerManager.resolveModelDir(repo: repo, modelsRoot: root) != nil
        XCTAssertTrue(isOnDisk)
        fail(repo)
        let view = PluginPackStatus(repo: repo, isOnDisk: isOnDisk, onFinish: {})

        var shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")
        try dismiss(in: view)

        XCTAssertNil(manager.downloads[repo])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")

        manager.downloads[repo] = .init(progress: 0.5, status: .downloading)
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("50%"), "\(shown)")

        manager.downloads[repo] = .init(status: .paused)
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")

        let weights = (dir as NSString).appendingPathComponent("model.safetensors")
        try FileManager.default.moveItem(atPath: partial, toPath: weights)
        fail(repo)
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")

        manager.downloads[repo] = .init(status: .completed)
        shown = try texts(in: view)
        XCTAssertTrue(shown.contains("On this Mac"), "\(shown)")

        manager.downloads[repo] = nil
        let sub = (dir as NSString).appendingPathComponent("mtp")
        try FileManager.default.createDirectory(atPath: sub, withIntermediateDirectories: true)
        try Data([1]).write(to: URL(fileURLWithPath: (sub as NSString).appendingPathComponent("x.partial")))
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
    }

    func testDismissingAFailedConfigOnlyDownloadStillOffersDownload() throws {
        let repo = "acme/plugin-config-only"
        let dir = DownloadManager.newLayoutDir(rootDir: root, repoId: repo)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))
        let isOnDisk = ServerManager.resolveModelDir(repo: repo, modelsRoot: root) != nil
        XCTAssertTrue(isOnDisk, "a config-only folder resolves")
        fail(repo)
        let view = PluginPackStatus(repo: repo, isOnDisk: isOnDisk, onFinish: {})

        var shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")
        try dismiss(in: view)

        XCTAssertNil(manager.downloads[repo])
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")
    }

    func testAWholeMediaPackWithoutATokenizerIsOnThisMac() throws {
        let repo = "acme/plugin-voice"
        let dir = DownloadManager.newLayoutDir(rootDir: root, repoId: repo)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        for (name, size) in [("config.json", 2), ("model.safetensors", 1 << 20)] {
            try Data(count: size).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
        let shown = try texts(in: PluginPackStatus(repo: repo, kind: "media", isOnDisk: true, onFinish: {}))
        XCTAssertTrue(shown.contains("On this Mac"), "\(shown)")
    }

    func testDismissingAFailedChatPackMissingItsTokenizerStillOffersDownload() throws {
        let repo = "acme/plugin-chat"
        let dir = DownloadManager.newLayoutDir(rootDir: root, repoId: repo)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3"}"#.utf8)
            .write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))
        try Data(count: 1 << 20)
            .write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("model.safetensors")))
        let isOnDisk = ServerManager.resolveModelDir(repo: repo, modelsRoot: root) != nil
        XCTAssertTrue(isOnDisk)
        fail(repo)
        let view = PluginPackStatus(repo: repo, kind: "model", isOnDisk: isOnDisk, onFinish: {})

        var shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")
        try dismiss(in: view)

        XCTAssertNil(manager.downloads[repo])
        shown = try texts(in: view)
        XCTAssertFalse(shown.contains("On this Mac"), "\(shown)")
        XCTAssertTrue(shown.contains("Download"), "\(shown)")
    }

    func testAFailedUpdateLeavesAWorkingPluginModelOnThisMac() throws {
        let repo = "acme/plugin-whole"
        let dir = (try writePartial(repo) as NSString).deletingLastPathComponent
        for (name, size) in [("config.json", 2), ("tokenizer.json", 2), ("model.safetensors", 1_000_001)] {
            try Data(count: size).write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent(name)))
        }
        fail(repo)
        let view = PluginPackStatus(repo: repo, isOnDisk: true, onFinish: {})
        var shown = try texts(in: view)
        XCTAssertTrue(shown.contains("On this Mac"), "\(shown)")
        XCTAssertFalse(shown.contains("Download"), "\(shown)")
        try dismiss(in: view)

        XCTAssertNil(manager.downloads[repo])
        shown = try texts(in: view)
        XCTAssertTrue(shown.contains("On this Mac"), "\(shown)")
        XCTAssertFalse(shown.contains("Download"), "\(shown)")
    }

    func testWelcomeRowDismissesItsFailure() throws {
        let pick = RecommendedModelPick.lfm3_1_7b
        let partial = try writePartial(pick.repoId)
        fail(pick.repoId)

        try dismiss(in: WelcomeModelRow(entry: WelcomeModelPick(category: "Chat", pick: pick, strength: "Fast"),
                                        isRecommended: false, onOpenChat: {}))

        XCTAssertNil(manager.downloads[pick.repoId])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    /// The narrowest hosts are a table column and the menu bar panel.
    func testALongErrorStaysBoundedAndAShortOneStaysSmall() {
        let long = String(repeating: "The server said no to this request. ", count: 60)
        XCTAssertLessThanOrEqual(height(of: long, width: ModelBrowserMetrics.actionWidth), 70)
        XCTAssertLessThanOrEqual(height(of: long, width: TrayMetrics.width), 70)
        XCTAssertLessThanOrEqual(height(of: "HTTP 500", width: TrayMetrics.width), 24)
        XCTAssertGreaterThan(height(of: long, width: TrayMetrics.width), 40, "more than a line or two shows")
    }

    // MARK: -

    private func height(of error: String, width: CGFloat) -> CGFloat {
        // `fixedSize` proposes no height, as the scrolling lists around these notes do.
        NSHostingView(rootView: DownloadFailureNote(repoId: "acme/x", error: error)
            .environmentObject(manager)
            .frame(width: width)
            .fixedSize(horizontal: false, vertical: true)).fittingSize.height
    }

    private func hfModel(_ id: String) -> HFModel {
        HFModel(id: id, downloads: 0, likes: 0, lastModified: nil, tags: nil, safetensors: nil, pipelineTag: nil)
    }

    private func assertDiscoverRowDismisses(_ model: HFModel) throws {
        let partial = try writePartial(model.id)
        fail(model.id)

        try dismiss(in: ModelBrowserRow(model: model, fitness: .fits, tier: .full)
            .environmentObject(ServerManager()))

        XCTAssertNil(manager.downloads[model.id])
        XCTAssertTrue(FileManager.default.fileExists(atPath: partial))
    }

    private func fail(_ repo: String) {
        manager.downloads[repo] = .init(status: .failed, error: "HTTP 500")
    }

    private func writePartial(_ repo: String) throws -> String {
        let dir = DownloadManager.newLayoutDir(rootDir: root, repoId: repo)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let path = (dir as NSString).appendingPathComponent("model.safetensors.partial")
        try Data(count: 16).write(to: URL(fileURLWithPath: path))
        return path
    }

    /// Presses the view's Dismiss button the way an accessibility client would.
    private func dismiss(in view: some View) throws {
        let button = try XCTUnwrap(element(helped: "Dismiss", under: host(view)), "no Dismiss button is shown")
        _ = button.accessibilityPerformPress?()
    }

    /// Every label and value the view shows.
    private func texts(in view: some View) throws -> [String] {
        var out: [String] = []
        func walk(_ node: AnyObject) {
            // `accessibilityValue` has two declarations, so it is asked for by name.
            let value = (node as? NSObject).flatMap { object in
                object.responds(to: Selector(("accessibilityValue")))
                    ? object.perform(Selector(("accessibilityValue")))?.takeUnretainedValue() as? String : nil
            }
            out += [node.accessibilityLabel?() ?? nil, node.accessibilityTitle?() ?? nil, value].compactMap { $0 }
            for child in node.accessibilityChildren?() ?? [] { walk(child as AnyObject) }
        }
        walk(host(view))
        return out
    }

    private func host(_ view: some View) -> NSView {
        let host = NSHostingView(rootView: view.environmentObject(manager).environmentObject(app).frame(width: 700))
        let window = NSWindow(contentRect: NSRect(x: -20000, y: -20000, width: 700, height: 300),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = host
        window.orderFrontRegardless()
        addTeardownBlock { @MainActor in window.orderOut(nil) }
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        return host
    }

    /// SwiftUI's accessibility nodes answer the AppKit messages without declaring the protocol.
    private func element(helped help: String, under node: AnyObject) -> AnyObject? {
        if node.accessibilityHelp?() == help { return node }
        for child in node.accessibilityChildren?() ?? [] {
            if let hit = element(helped: help, under: child as AnyObject) { return hit }
        }
        return nil
    }
}
