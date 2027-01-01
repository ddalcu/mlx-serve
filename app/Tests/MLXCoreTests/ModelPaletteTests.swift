import SwiftUI
import XCTest
@testable import MLXCore

/// ⌘L — the model switcher. The pill's menu is the mouse route to the same
/// rows; this is the typing one, so what it OFFERS and what a pick MEANS are
/// the two things that must not drift from it.
final class ModelPaletteTests: XCTestCase {

    private func local(_ name: String,
                       path: String? = nil,
                       type: String = "gemma4",
                       source: LocalModelSource = .mlxServe,
                       kind: ModelKind = .base,
                       size: String = "5 GB") -> LocalModel {
        LocalModel(id: "\(source):\(name)", name: name, path: path ?? "/models/\(name)",
                   sizeFormatted: size, modelType: type, source: source, kind: kind)
    }

    private func lan(_ id: String, peer: String) -> ModelInfo {
        var info = ModelInfo(name: id, quantBits: 4, layers: 1, hiddenSize: 1,
                             vocabSize: 1, contextLength: 4096, modelMaxTokens: 4096)
        info.lanPeer = peer
        info.loaded = false
        info.capabilities = ["chat"]
        return info
    }

    // MARK: - What it offers

    func testLoadedChatModelsLeadUntilUnloaded() {
        let body = #"{"data":[{"id":"cold","loaded":false},{"id":"org/hot","loaded":true,"capabilities":["chat","vision"]},{"id":"media","loaded":true,"capabilities":["image"]}]}"#
        let served = APIClient.parseModelsBody(Data(body.utf8)).models
        let library = [local("cold"), local("media"), local("org/hot", path: "/snapshot", source: .lmStudio)]
        var peer = lan("remote@studio", peer: "studio")
        peer.loaded = true
        let rows = ModelPalette.rows(local: library, lan: [peer], served: served)
        XCTAssertEqual(rows.map(\.tag), ["/snapshot", "lan:remote@studio", "/models/cold", "/models/media"])
        XCTAssertEqual(rows.map(\.section), ["Currently Loaded", "Currently Loaded",
                                            LocalModelSource.mlxServe.sectionTitle, LocalModelSource.mlxServe.sectionTitle])
        XCTAssertEqual(rows.map(\.isLoaded), [true, true, false, false])
        let stopped = ModelPalette.rows(local: library, lan: [])
        XCTAssertEqual(stopped.map(\.tag), library.map(\.path))
        XCTAssertFalse(stopped.contains(where: \.isLoaded))
    }

    func testGGUFStemIdentifiesOnlyTheLoadedQuant() {
        let body = #"{"data":[{"id":"Next-IQ3_S-00001-of-00002","loaded":true}]}"#
        let served = APIClient.parseModelsBody(Data(body.utf8)).models
        let cold = local("org/Next", path: "/models/org/Next/Next-Q4.gguf")
        let hot = local("org/Next", path: "/models/org/Next/IQ3_S/Next-IQ3_S-00001-of-00002.gguf")
        let rows = ModelPalette.rows(local: [cold, hot], lan: [], served: served)
        XCTAssertEqual(rows.filter(\.isLoaded).map(\.tag), [hot.path])
        let repo = APIClient.parseModelInfo(["id": "org/Next", "loaded": true])
        let shared = ModelPalette.rows(local: [cold, hot], lan: [], served: [repo], selectedPath: hot.path)
        XCTAssertEqual(shared.filter(\.isLoaded).map(\.tag), [hot.path])
    }

    func testGGUFVariantCanBePickedByItsServedStem() throws {
        let body = #"{"data":[{"id":"org/Next"},{"id":"Next-Q4","loaded":true},{"id":"Next-Q4+glp"}]}"#
        let served = APIClient.parseModelsBody(Data(body.utf8)).models
        let model = local("org/Next", path: "/models/org/Next/Next-Q4.gguf")
        let rows = ModelPalette.rows(local: [model], lan: [], served: served)
        let variant = try XCTUnwrap(model.glpVariant(in: served))
        XCTAssertEqual(variant.id, "Next-Q4+glp")
        XCTAssertEqual(rows.filter(\.isLoaded).map(\.tag), [model.path, variant.tag])
        var peer = lan("Next-Q4", peer: "studio")
        peer.glpID = "remote+glp"
        XCTAssertNil(model.glpVariant(in: [peer]))
    }

    func testGGUFFolderOwnsOnlyOneQuantAfterSwitchingAway() {
        let q4 = local("org/Next", path: "/models/org/Next/Next-Q4.gguf")
        let q8 = local("org/Next", path: "/models/org/Next/Q8/Next-Q8-00001-of-00002.gguf")
        let library = [q8, q4]
        let repo = APIClient.parseModelInfo(["id": "org/Next", "loaded": true])
        for selected in ["", "/models/other", q8.path] {
            let rows = ModelPalette.rows(local: library, lan: [], served: [repo], selectedPath: selected)
            let path = selected == q8.path ? q8.path : q4.path
            XCTAssertEqual(rows.filter(\.isLoaded).map(\.tag), [path])
            for model in library {
                XCTAssertEqual(ModelUseState.resolve(path: model.path, selectedPath: selected,
                                                     serverStatus: .running, rows: [repo], local: library),
                               model.path == path ? .inUse : .idle)
            }
        }
        let stem = APIClient.parseModelInfo(["id": "Next-Q8-00001-of-00002", "loaded": true])
        let both = ModelPalette.rows(local: library, lan: [], served: [repo, stem], selectedPath: q8.path)
        XCTAssertEqual(both.filter(\.isLoaded).map(\.tag), [q8.path, q4.path])
        XCTAssertEqual(ModelUseState.resolve(path: q4.path, selectedPath: q8.path,
                                             serverStatus: .running, rows: [repo, stem], local: library), .inUse)
    }

    func testCachedModelsAreIgnoredWhileServerIsDown() {
        let stale = APIClient.parseModelInfo(["id": "hot", "loaded": true])
        var peer = lan("remote@studio", peer: "studio")
        peer.loaded = true
        for status in [ServerStatus.error("exited"), .stopped, .starting] {
            let rows = ModelPalette.rows(local: [local("hot")], lan: [peer], served: [stale], serverStatus: status)
            XCTAssertEqual(rows.map(\.tag), ["/models/hot"])
            XCTAssertFalse(rows.contains(where: \.isLoaded))
        }
    }

    func testProviderAvailabilityDoesNotImplyResidency() {
        var provider = lan("shared", peer: "cloud")
        provider.provider = "cloud"
        provider.loaded = true
        let rows = ModelPalette.rows(local: [local("shared")], lan: [provider], served: [provider])
        XCTAssertEqual(rows.map(\.section), [LocalModelSource.mlxServe.sectionTitle, ModelPalette.providersSection])
    }

    /// Same filter as the composer's pill (`isChatPickable`): a drafter, a
    /// media checkpoint or an embeddings encoder in this list is a row that
    /// 400s the next message.
    func testOnlyChatPickableModelsGetARow() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/gemma-4-e4b-it-4bit"),
            local("mlx-community/gemma-4-e4b-it-assistant-bf16", type: "gemma4", kind: .drafter),
            local("ddalcu/LTX-2.5-MLX-Serve-8bit", type: "AudioVideo"),
            local("mlx-community/bge-small-en-v1.5", type: "bert"),
        ], lan: [])
        XCTAssertEqual(rows.map(\.tag), ["/models/mlx-community/gemma-4-e4b-it-4bit"])
    }

    /// Local groups in `LocalModelSource.allCases` order, network last — the
    /// pill's own order, because a second ordering is a second answer to
    /// "which model is at the top of the list?".
    func testGroupsFollowThePillsOrderWithTheNetworkLast() {
        let rows = ModelPalette.rows(local: [
            local("other/llama-3-8b", type: "llama", source: .lmStudio),
            local("mlx-community/gemma-4-e4b-it-4bit"),
        ], lan: [lan("qwen3-8b@studio", peer: "studio")])
        XCTAssertEqual(rows.map(\.section),
                       [LocalModelSource.mlxServe.sectionTitle,
                        LocalModelSource.lmStudio.sectionTitle,
                        ModelPalette.networkSection])
    }

    /// The title drops the repo's author, so two authors' builds of one model
    /// read the same; the author rides beside it. A flat folder has none.
    func testARowCarriesItsAuthor() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/Qwen3-8B-4bit", type: "qwen3"),
            local("lmstudio-community/Qwen3-8B-4bit", type: "qwen3"),
            local("Qwen3-8B-4bit", type: "qwen3"),
        ], lan: [lan("mlx-community/Qwen3-8B-4bit@studio", peer: "studio")])
        XCTAssertEqual(rows.map(\.author), ["mlx-community", "lmstudio-community", "", "mlx-community"])
        XCTAssertEqual(Set(rows.prefix(3).map(\.title)).count, 1, "same title: the author is what tells them apart")
    }

    /// "Custom Folder" alone does not say which folder; its heading names the path.
    func testTheCustomFolderHeadingNamesItsPath() {
        let custom = LocalModelSource.custom.sectionTitle
        XCTAssertEqual(ModelPalette.heading(custom, customFolder: "/Volumes/4TB/models"),
                       "Custom Folder (/Volumes/4TB/models)")
        XCTAssertEqual(ModelPalette.heading(custom, customFolder: nil), "Custom Folder")
        XCTAssertEqual(ModelPalette.heading(LocalModelSource.mlxServe.sectionTitle, customFolder: "/x"),
                       "MLX-Serve Models")
    }

    /// A peer entry that does not advertise chat is somebody else's image
    /// model — the same `lanModels(capability:)` question the pill asks.
    func testANetworkRowMustAdvertiseChat() {
        var media = lan("ltx@studio", peer: "studio")
        media.capabilities = ["video"]
        let rows = ModelPalette.rows(local: [], lan: [lan("qwen3-8b@studio", peer: "studio"), media])
        XCTAssertEqual(rows.map(\.tag), ["lan:qwen3-8b@studio"])
    }

    // MARK: - What a pick means

    /// The palette decides nothing about loading: it hands back a
    /// `ChatModelSelection` tag, so the local/LAN split stays in the one place
    /// the tray and the pill already read.
    func testRowsCarryChatModelSelectionTags() {
        let rows = ModelPalette.rows(local: [local("mlx-community/gemma-4-e4b-it-4bit")],
                                     lan: [lan("qwen3-8b@studio", peer: "studio")])
        XCTAssertEqual(ChatModelSelection.action(for: rows[0].tag),
                       .selectLocal("/models/mlx-community/gemma-4-e4b-it-4bit"))
        XCTAssertEqual(ChatModelSelection.action(for: rows[1].tag), .selectLan("qwen3-8b@studio"))
    }

    // MARK: - Filtering

    func testFilteringIsCaseInsensitiveAndMatchesTheRepoId() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/gemma-4-e4b-it-4bit"),
            local("mlx-community/Qwen3.6-27B-8bit", type: "qwen3_5"),
        ], lan: [])
        XCTAssertEqual(ModelPalette.filtered(rows, query: "GEMMA").count, 1)
        XCTAssertEqual(ModelPalette.filtered(rows, query: "e4b").first?.tag,
                       "/models/mlx-community/gemma-4-e4b-it-4bit")
        XCTAssertEqual(ModelPalette.filtered(rows, query: "").count, 2, "an empty query hides nothing")
        XCTAssertEqual(ModelPalette.filtered(rows, query: "   ").count, 2, "…nor does whitespace")
        XCTAssertTrue(ModelPalette.filtered(rows, query: "mistral").isEmpty)
    }

    /// Every word must land, so a second word NARROWS instead of starting a
    /// new search — "qwen 8bit" is how you tell two quants of one repo apart.
    func testEveryWordOfTheQueryMustMatch() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/Qwen3.6-27B-8bit", type: "qwen3_5"),
            local("mlx-community/Qwen3.6-27B-4bit", type: "qwen3_5"),
        ], lan: [])
        XCTAssertEqual(ModelPalette.filtered(rows, query: "qwen 8bit").map(\.tag),
                       ["/models/mlx-community/Qwen3.6-27B-8bit"])
        XCTAssertTrue(ModelPalette.filtered(rows, query: "qwen mistral").isEmpty)
    }

    /// The on-disk PATH is not searchable text. Every model under
    /// `~/.mlx-serve/models` shares most of one, so matching it makes "models",
    /// "users" and the account name match everything — a filter that answers
    /// "all of them" is a filter that has stopped working.
    func testTheFilesystemPathIsNotMatched() {
        let rows = ModelPalette.rows(
            local: [local("mlx-community/gemma-4-e4b-it-4bit",
                          path: "/Users/pat/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit")],
            lan: [])
        XCTAssertTrue(ModelPalette.filtered(rows, query: "Users").isEmpty)
        XCTAssertTrue(ModelPalette.filtered(rows, query: "mlx-serve").isEmpty)
        XCTAssertEqual(ModelPalette.filtered(rows, query: "gemma").count, 1)
    }

    /// A peer's name is worth typing: "studio" is how you ask for the models
    /// on the other Mac.
    func testANetworkRowIsFoundByItsPeerName() {
        let rows = ModelPalette.rows(local: [], lan: [lan("qwen3-8b@studio", peer: "studio")])
        XCTAssertEqual(ModelPalette.filtered(rows, query: "studio").count, 1)
    }

    // MARK: - Selection

    /// ⌘L then Return must be a no-op, not a switch to whatever sorts first:
    /// opening the picker is not asking to change model.
    func testSelectionOpensOnTheCurrentModel() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/gemma-4-e4b-it-4bit"),
            local("mlx-community/Qwen3.6-27B-8bit", type: "qwen3_5"),
        ], lan: [])
        XCTAssertEqual(ModelPalette.selection(in: rows, current: rows[1].tag), 1)
    }

    /// Chatting over the network, the LAN row is the current one — the same
    /// precedence `ChatModelSelection.tag` gives it.
    func testTheNetworkRowCanBeTheCurrentOne() {
        let rows = ModelPalette.rows(local: [local("mlx-community/gemma-4-e4b-it-4bit")],
                                     lan: [lan("qwen3-8b@studio", peer: "studio")])
        let current = ChatModelSelection.tag(localPath: "/models/mlx-community/gemma-4-e4b-it-4bit",
                                             lanChatModelId: "qwen3-8b@studio")
        XCTAssertEqual(ModelPalette.selection(in: rows, current: current), 1)
    }

    /// A current model the list does not hold (filtered out, or a peer that
    /// just went away) falls to the top rather than nowhere — and an empty
    /// list selects nothing instead of row zero, which does not exist.
    func testAnAbsentCurrentModelSelectsTheTopRow() {
        let rows = ModelPalette.rows(local: [local("mlx-community/gemma-4-e4b-it-4bit")], lan: [])
        XCTAssertEqual(ModelPalette.selection(in: rows, current: "lan:gone@studio"), 0)
        XCTAssertNil(ModelPalette.selection(in: [], current: "anything"))
    }

    /// Arrows CLAMP. Wrapping means holding ↓ past the last model silently
    /// puts you back on the first one, and Return then loads a model nobody
    /// was looking at.
    func testArrowsClampAtBothEnds() {
        XCTAssertEqual(ModelPalette.move(0, by: -1, count: 3), 0)
        XCTAssertEqual(ModelPalette.move(2, by: 1, count: 3), 2)
        XCTAssertEqual(ModelPalette.move(0, by: 1, count: 3), 1)
        XCTAssertNil(ModelPalette.move(0, by: 1, count: 0), "nothing to select in an empty list")
        XCTAssertEqual(ModelPalette.move(nil, by: 1, count: 3), 0, "the first arrow key starts at the top")
    }

    /// Typing shrinks the list under the selection, so the index is clamped
    /// where it is READ — an index into rows that no longer exist is the
    /// out-of-bounds trap, and the row it names has changed anyway.
    func testAShrinkingListPullsTheSelectionBackInRange() {
        let rows = ModelPalette.rows(local: [
            local("mlx-community/gemma-4-e4b-it-4bit"),
            local("mlx-community/Qwen3.6-27B-8bit", type: "qwen3_5"),
        ], lan: [])
        let narrowed = ModelPalette.filtered(rows, query: "gemma")
        XCTAssertEqual(ModelPalette.tag(at: 1, in: narrowed), nil)
        XCTAssertEqual(ModelPalette.clamped(1, count: narrowed.count), 0)
        XCTAssertNil(ModelPalette.clamped(0, count: 0))
    }

    // MARK: - Rows read as models

    /// Two rows that read identically are a coin flip. `duplicateNames` is the
    /// pill's own answer; here the engine rides the DETAIL line, since the list
    /// has no checkmark keyed by title to protect.
    func testDuplicateNamesAreToldApartByEngine() {
        let mlx = local("org/model-x")
        var gguf = local("org/model-x", path: "/models/org/model-x.gguf", type: "llama")
        gguf.quantFile = "model-x-Q4_K_M.gguf"
        let rows = ModelPalette.rows(local: [mlx, gguf], lan: [])
        XCTAssertEqual(rows.count, 2)
        XCTAssertNotEqual(rows[0].detail, rows[1].detail)
    }

    /// The title is the readable name (`ModelDisplayName`), the same rename the
    /// pill shows — the repo id stays the identity underneath and stays
    /// searchable.
    func testTitleIsTheReadableName() {
        let rows = ModelPalette.rows(local: [local("mlx-community/gemma-4-e4b-it-4bit")], lan: [])
        XCTAssertEqual(rows[0].title, ModelDisplayName.pretty("mlx-community/gemma-4-e4b-it-4bit"))
        XCTAssertEqual(ModelPalette.filtered(rows, query: "mlx-community").count, 1,
                       "the repo id is still what you can type")
    }

    // MARK: - Wiring

    private func source(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MLXCoreTests
            .deletingLastPathComponent()   // Tests
            .deletingLastPathComponent()   // app
        return try String(contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
    }

    /// Two sheets on one window is one sheet plus a thing nobody can see, and
    /// the gate is the blocking one — so it stands down while the palette is
    /// up, exactly as it already stands down over the models pane. Deferred,
    /// never dismissed: it presents again the moment the palette closes.
    func testTheGateStandsDownWhileThePaletteIsUp() {
        XCTAssertFalse(
            ChatWorkspace.gateShouldPresent(gateIsBlocking: true, cancelled: false,
                                            workspace: .conversation, welcomePresented: false,
                                            palettePresented: true))
        XCTAssertTrue(
            ChatWorkspace.gateShouldPresent(gateIsBlocking: true, cancelled: false,
                                            workspace: .conversation, welcomePresented: false,
                                            palettePresented: false))
    }

    /// ⌘L is a menu key equivalent, so it works from anywhere in the app — and
    /// it goes through the ONE door on `AppState`, which both sets the flag and
    /// brings the chat window forward. A command that flipped the flag itself
    /// would open a picker on a window nobody is looking at.
    func testCommandLIsTheShortcutAndItRoutesThroughTheOneDoor() throws {
        let app = try source("Sources/MLXServe/MLXServeApp.swift")
        XCTAssertTrue(app.contains(#".keyboardShortcut("l", modifiers: [.command])"#),
                      "⌘L must be bound in the menus")
        XCTAssertTrue(app.contains("appState.showModelPalette()"),
                      "the command opens the palette through AppState's door")
    }

    /// ONE presentation site: a popover on the pill, so a click outside dismisses it (a sheet cannot).
    func testThePaletteIsPresentedExactlyOnce() throws {
        let pill = try source("Sources/MLXServe/Views/ChatModelPill.swift")
        let chat = try source("Sources/MLXServe/Views/ChatView.swift")
        XCTAssertEqual(pill.components(separatedBy: "ModelPaletteSheet(").count - 1, 1)
        XCTAssertTrue(pill.contains(".popover(isPresented: $appState.modelPalettePresented"))
        XCTAssertFalse(chat.contains("ModelPaletteSheet("))
    }

    /// The pill's click opens this palette through the one door, so a long list filters as you type.
    func testThePillOpensThePalette() throws {
        let pill = try source("Sources/MLXServe/Views/ChatModelPill.swift")
        XCTAssertTrue(pill.contains("appState.showModelPalette()"), "the pill opens the ⌘L palette")
        XCTAssertFalse(pill.contains("Menu {"), "the pill must not fall back to an unfilterable menu")
    }

    /// Applying a pick is ONE method. The tray and the pill each had their own
    /// copy of "clear the LAN id, then set the path"; a third would be the
    /// per-surface-copy class the tag semantics themselves were centralised to
    /// avoid. The pill picks through the palette it opens.
    func testEverySurfaceAppliesAPickThroughTheOneMethod() throws {
        for file in ["Sources/MLXServe/Views/StatusMenuView.swift",
                     "Sources/MLXServe/Views/ModelPaletteSheet.swift"] {
            let text = try source(file)
            XCTAssertTrue(text.contains("applyChatModelPick("),
                          "\(file) must apply a pick through AppState.applyChatModelPick")
        }
        for file in ["Sources/MLXServe/Views/ChatModelPill.swift",
                     "Sources/MLXServe/Views/StatusMenuView.swift",
                     "Sources/MLXServe/Views/ModelPaletteSheet.swift"] {
            XCTAssertFalse(try source(file).contains("appState.selectedModelPath ="),
                           "\(file) must not re-implement what picking a model means")
        }
    }

    func testGLPVariantSharesOneLocalModel() {
        let body = #"{"data":[{"id":"org/q+glp"},{"id":"org/q"},{"id":"unpaired+glp"}]}"#
        let models = APIClient.parseModelsBody(Data(body.utf8)).models
        XCTAssertEqual(models.map(\.name), ["org/q", "unpaired+glp"])
    }

    @MainActor
    func testGLPSelectionRoutesOnlyTheChosenPath() throws {
        let server = ServerManager()
        let previous = server.lanChatModelId
        defer { server.lanChatModelId = previous }
        server.lanChatModelId = nil
        let body = #"{"data":[{"id":"org/q"},{"id":"org/q+glp"},{"id":"other+glp","lan_peer":"mac"},{"id":"other"}]}"#
        server.allModels = APIClient.parseModelsBody(Data(body.utf8)).models
        let model = local("org/q", path: "/disk/snapshot")
        let rows = ModelPalette.rows(local: [model, local("other")], lan: [], served: server.allModels)
        XCTAssertEqual(rows.map(\.tag), [model.path, "glp:/disk/snapshot", "/models/other"])
        XCTAssertEqual(ModelPalette.filtered(rows, query: "+glp").map(\.tag), ["glp:/disk/snapshot"])
        let variant = try XCTUnwrap(model.glpVariant(in: server.allModels))
        XCTAssertEqual(variant.tag, "glp:/disk/snapshot")
        XCTAssertEqual(server.chatRequestModelId(selectedPath: model.path), model.path)
        server.chatGLP = variant
        XCTAssertEqual(server.chatRequestModelId(selectedPath: model.path), "org/q+glp")
        XCTAssertEqual(server.chatRequestModelId(selectedPath: "/other"), "/other")
        server.lanChatModelId = "remote@mac"
        XCTAssertEqual(server.chatRequestModelId(selectedPath: model.path), "remote@mac")
        XCTAssertEqual(variant.benchmarkID(resident: server.allModels[0]), "org/q+glp")
        XCTAssertNil(variant.benchmarkID(resident: server.allModels.last!))
        server.allModels = []
        XCTAssertNil(server.chatGLP)
    }

    // MARK: - The drawn row

    @MainActor
    private func rowView(index: Int = 0, onPick: @escaping () -> Void = {},
                         onOpenSettings: (() -> Void)? = nil) -> ModelPaletteRowView {
        let row = ModelPalette.rows(local: [local("a/one")], lan: [])[0]
        return ModelPaletteRowView(index: index, row: row, isCurrent: false, isSelected: false, hasOverrides: false,
                                   onPick: onPick, onHoverEnter: {}, onOpenSettings: onOpenSettings)
    }

    /// Filtering moves a row without changing it; an equal row keeps its old hover closure, and Return then
    /// loads whatever sits at the old position.
    @MainActor
    func testARowThatMovedIsNotEqualToWhereItWas() {
        XCTAssertTrue(rowView(index: 2) == rowView(index: 2))
        XCTAssertFalse(rowView(index: 2) == rowView(index: 0))
    }

    /// The padding around a row belongs to its button: a click there picks it.
    @MainActor
    func testTheRowsEdgesTakeTheClick() throws {
        var picks = 0, opened = 0
        let host = NSHostingView(rootView: rowView(onPick: { picks += 1 }, onOpenSettings: { opened += 1 })
            .frame(width: 400))
        let height = host.fittingSize.height
        let window = NSWindow(contentRect: NSRect(x: -20000, y: -20000, width: 400, height: height),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = host
        window.orderFrontRegardless()
        addTeardownBlock { @MainActor in window.orderOut(nil) }
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        func click(_ x: CGFloat, _ y: CGFloat) {
            for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                window.sendEvent(NSEvent.mouseEvent(with: type, location: NSPoint(x: x, y: y), modifierFlags: [],
                                                    timestamp: ProcessInfo.processInfo.systemUptime,
                                                    windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                                    clickCount: 1, pressure: 1)!)
                RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            }
        }

        click(100, height / 2)
        XCTAssertEqual(picks, 1, "the middle of the row")
        click(4, height / 2)
        XCTAssertEqual(picks, 2, "the leading inset")
        click(100, height - 2)
        XCTAssertEqual(picks, 3, "the top inset")
        click(100, 2)
        XCTAssertEqual(picks, 4, "the bottom inset")
        click(396, height / 2)
        XCTAssertEqual(opened, 1, "the trailing inset is the settings button's")
    }

    func testGroupedPreservesFlatIndicesAndLocalPathsOnlyForLocalModels() {
        let rows = ModelPalette.rows(local: [
            local("a/one", source: .mlxServe),
            local("b/two", source: .custom),
            local("c/three", source: .custom),
        ], lan: [lan("remote@studio", peer: "studio")])

        XCTAssertEqual(rows.map(\.localPath), ["/models/a/one", "/models/b/two", "/models/c/three", nil])

        let sections = ModelPalette.grouped(rows)
        XCTAssertEqual(sections.map(\.section), [
            LocalModelSource.mlxServe.sectionTitle,
            LocalModelSource.custom.sectionTitle,
            ModelPalette.networkSection,
        ])
        XCTAssertEqual(sections.flatMap { $0.entries.map(\.index) }, [0, 1, 2, 3])

        var file = ModelSettingsFile()
        var o = ModelOverride()
        o.ctxSize = 32768
        file.set(o, for: "/models/b/two")
        XCTAssertFalse(file.hasSettings(for: "/models/a/one"))
        XCTAssertTrue(file.hasSettings(for: "/models/b/two"))
    }
}
