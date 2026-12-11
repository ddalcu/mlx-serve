import XCTest
@testable import MLXCore

/// The chat model a picker shows and what picking a row means.
///
/// Extracted because there are now TWO pickers (the menu-bar tray and the chat
/// window's toolbar) and they must agree. A per-surface copy of this logic is
/// exactly how one picker ends up ignoring a LAN selection — the same class as
/// the rule that a chat surface routes through `server.chatModelId` rather than
/// reading `modelInfo?.name` for itself.
final class ChatModelSelectionTests: XCTestCase {

    func testLanSelectionWinsOverTheLocalPath() {
        // A LAN chat is served by another Mac; the local `selectedModelPath` is
        // still set underneath and must not be what the picker ticks.
        XCTAssertEqual(
            ChatModelSelection.tag(localPath: "/models/local", lanChatModelId: "qwen@studio"),
            "lan:qwen@studio")
    }

    func testLocalPathIsTheTagWhenNoLanModelIsSelected() {
        XCTAssertEqual(ChatModelSelection.tag(localPath: "/models/local", lanChatModelId: nil),
                       "/models/local")
    }

    func testPickingALanRowSelectsTheLanModel() {
        XCTAssertEqual(ChatModelSelection.action(for: "lan:qwen@studio"), .selectLan("qwen@studio"))
    }

    func testPickingALocalRowClearsTheLanSelection() {
        // Without the clear, a local pick would leave the LAN id set and every
        // turn would keep going out to the network.
        XCTAssertEqual(ChatModelSelection.action(for: "/models/local"), .selectLocal("/models/local"))
    }

    func testTagsRoundTrip() {
        // Class guard: whatever the picker shows must decode back to the same
        // choice, or the checkmark lands on a row that isn't what loads.
        for (path, lan) in [("/a", nil), ("/b", "m@peer"), ("", "x@y")] as [(String, String?)] {
            let tag = ChatModelSelection.tag(localPath: path, lanChatModelId: lan)
            switch ChatModelSelection.action(for: tag) {
            case .selectLan(let id): XCTAssertEqual(id, lan)
            case .selectLocal(let p): XCTAssertEqual(p, path)
            case .selectApple: XCTFail("no apple tag was built")
            }
        }
    }

    func testAPathContainingTheLanWordIsNotTreatedAsALanId() {
        // Only the "lan:" PREFIX marks a network row — a local folder called
        // "lan" or a path with "lan:" inside it must still load locally.
        XCTAssertEqual(ChatModelSelection.action(for: "/Users/me/lan/models"),
                       .selectLocal("/Users/me/lan/models"))
    }

    // MARK: - What the pill SHOWS
    //
    // The pill names the model answering this conversation and says whether it
    // is ready. Two things it got wrong: a Hugging Face cache model is stored
    // under `models--<org>--<repo>/snapshots/<commit>/`, so the server's id for
    // it is the COMMIT HASH (registry ids are the dir basename) and the pill
    // rendered a hex string where the tray — which reads our own scan — showed
    // the repo id; and a hot switch keeps answering on the OLD model until the
    // new one is resident, so a big model loaded for a minute with the pill
    // still naming the previous one and a green dot beside it.

    private func local(_ path: String, _ name: String) -> LocalModel {
        LocalModel(id: name, name: name, path: path, sizeFormatted: "4 GB",
                   modelType: "qwen3", source: .mlxServe, kind: .base)
    }

    private var hfCacheModel: LocalModel {
        local("/Users/me/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/9f0ea3c1d2",
              "mlx-community/Qwen3.5-4B-MLX-4bit")
    }

    func testAnHfCacheModelShowsItsRepoIdNotTheCommitHash() {
        let m = hfCacheModel
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: "9f0ea3c1d2",
                                                 loadingPath: nil,
                                                 selectedPath: m.path,
                                                 models: [m])
        XCTAssertEqual(state.name, "mlx-community/Qwen3.5-4B-MLX-4bit")
        XCTAssertFalse(state.isLoading)
    }

    func testAGgufQuantShowsItsOwnLabelNotTheFileStemTheServerNamesItBy() {
        // A `.gguf` file loaded by path is registered under its file stem, so
        // a split shard read as "…1 Of 00002" in the pill while the tray was right.
        let m = local("/models/SC117/Next-GGUF/IQ3_S/Next-IQ3_S-00001-of-00002.gguf", "SC117/Next-GGUF")
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: "Next-IQ3_S-00001-of-00002",
                                                 loadingPath: nil,
                                                 selectedPath: m.path,
                                                 models: [m])
        XCTAssertEqual(state.name, m.displayLabel)
    }

    func testAResidentModelWeDidNotPickNamesThePickAsNotLoaded() {
        // Another model is resident (the server's start model, a gen pane),
        // but the chat request names the PICK and loads it. The pill names
        // what the next message goes to and says it is not loaded yet —
        // naming the resident one with a green dot promised the wrong model.
        let m = hfCacheModel
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: "some/other-model",
                                                 loadingPath: nil,
                                                 selectedPath: m.path,
                                                 models: [m])
        XCTAssertEqual(state.name, m.displayLabel)
        XCTAssertFalse(state.isResident)
        XCTAssertFalse(state.isLoading)
    }

    func testTheResidentPickReadsAsLoaded() {
        let m = hfCacheModel
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: m.name,
                                                 loadingPath: nil,
                                                 selectedPath: m.path,
                                                 models: [m])
        XCTAssertTrue(state.isResident)
    }

    func testWithNothingPickedTheResidentModelIsShown() {
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: "some/other-model",
                                                 loadingPath: nil,
                                                 selectedPath: "",
                                                 models: [hfCacheModel])
        XCTAssertEqual(state.name, "some/other-model")
        XCTAssertTrue(state.isResident)
    }

    func testASwitchInFlightNamesTheModelBeingLoadedAndSaysItIsLoading() {
        // The server answers on the old model for the whole load, so
        // `residentName` is the PREVIOUS one here — the pill must show what
        // the user just picked, with the spinner.
        let old = local("/models/mlx-community/gemma", "mlx-community/gemma-4-12b")
        let new = local("/models/ddalcu/qwen38", "ddalcu/Qwen3.8-27B-MLX-Serve-4bit")
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: old.name,
                                                 loadingPath: new.path,
                                                 selectedPath: new.path,
                                                 models: [old, new])
        XCTAssertEqual(state.name, "ddalcu/Qwen3.8-27B-MLX-Serve-4bit")
        XCTAssertTrue(state.isLoading)
    }

    func testALoadOfAPathWeHaveNoLabelForNamesThatPathNotTheOldModel() {
        // A load can be in flight for a path outside the pickable list (the
        // model turned non-pickable mid-session, a custom dir). Naming the
        // still-resident PREVIOUS model beside the spinner says the wrong
        // model is loading — the path's own basename is the honest fallback.
        let old = local("/models/mlx-community/gemma", "mlx-community/gemma-4-12b")
        let state = ChatModelSelection.pillState(lanChatModelId: nil,
                                                 residentName: old.name,
                                                 loadingPath: "/models/custom/my-model",
                                                 selectedPath: "/models/custom/my-model",
                                                 models: [old])
        XCTAssertEqual(state.name, "my-model")
        XCTAssertTrue(state.isLoading)
    }

    func testALanPickIsNeverShownAsLoading() {
        // A LAN model loads nothing here; a stale in-flight path must not make
        // a conversation that is already answering look busy.
        let m = hfCacheModel
        let state = ChatModelSelection.pillState(lanChatModelId: "qwen@studio",
                                                 residentName: nil,
                                                 loadingPath: m.path,
                                                 selectedPath: m.path,
                                                 models: [m])
        XCTAssertEqual(state.name, "qwen@studio")
        XCTAssertFalse(state.isLoading)
    }

    func testNothingSelectedAsksForAModel() {
        let state = ChatModelSelection.pillState(lanChatModelId: nil, residentName: nil,
                                                 loadingPath: nil, selectedPath: "", models: [])
        XCTAssertEqual(state.name, ChatModelSelection.noModelPlaceholder)
        XCTAssertFalse(state.isLoading)
    }

    func testASelectedButNotYetResidentModelStillReadsAsItself() {
        // Server down, or the model picked before the first start: the pill
        // names the pick rather than falling through to "Select a model".
        let m = hfCacheModel
        let state = ChatModelSelection.pillState(lanChatModelId: nil, residentName: nil,
                                                 loadingPath: nil, selectedPath: m.path, models: [m])
        XCTAssertEqual(state.name, "mlx-community/Qwen3.5-4B-MLX-4bit")
    }

    // MARK: - Header name
    //
    // The toolbar pill drops the org, which is the half of a Hugging Face id
    // that is identical across most of your models and was eating the width
    // budget mid-truncation ("mlx-commun…B-it-qat-4bit" told you nothing). The
    // MENU keeps full ids — that is where you're choosing between them, and two
    // orgs can ship the same model name.

    func testTheHeaderDropsTheOrg() {
        XCTAssertEqual(ChatModelPill.headerName("mlx-community/gemma-3-12b-it-qat-4bit"),
                       "gemma-3-12b-it-qat-4bit")
    }

    func testANameWithNoOrgIsUnchanged() {
        XCTAssertEqual(ChatModelPill.headerName("Select a model"), "Select a model")
        XCTAssertEqual(ChatModelPill.headerName("gemma-3-12b"), "gemma-3-12b")
    }

    /// A LAN id is `org/model@peer` — dropping the org must keep the peer, or
    /// the pill stops saying the answer is coming from another Mac.
    func testALanIdKeepsItsPeer() {
        XCTAssertEqual(ChatModelPill.headerName("mlx-community/qwen3-4b@studio"),
                       "qwen3-4b@studio")
    }

    /// Nested ids and a stray trailing slash must not produce an empty pill.
    func testDegenerateFormsNeverGoEmpty() {
        XCTAssertEqual(ChatModelPill.headerName("a/b/c"), "c")
        XCTAssertEqual(ChatModelPill.headerName("org/"), "org/")
        XCTAssertEqual(ChatModelPill.headerName(""), "")
    }
}

/// The red "Start" button beside the chat model picker: when it shows, and what
/// it says. The chat window is where you find out the server is down — the pill
/// just goes grey — so the fix has to be reachable from there rather than only
/// from the tray.
final class ChatServerStartControlTests: XCTestCase {

    /// A running server has nothing to start.
    func testHiddenWhileRunning() {
        XCTAssertEqual(ChatServerStartControl.resolve(status: .running, hasStartableModel: true), .hidden)
    }

    /// Stopped, with something to load: the button, in red.
    func testStartOfferedWhenStopped() {
        XCTAssertEqual(ChatServerStartControl.resolve(status: .stopped, hasStartableModel: true), .start)
        XCTAssertEqual(ChatServerStartControl.start.title, "Start")
        XCTAssertTrue(ChatServerStartControl.start.isRed)
    }

    /// A crashed server is offered the same way — "Error" in the tray is not an
    /// instruction, and the recovery is identical.
    func testStartOfferedAfterAnError() {
        XCTAssertEqual(ChatServerStartControl.resolve(status: .error("boom"), hasStartableModel: true), .start)
    }

    /// The same control keeps reporting while the model loads (which takes tens
    /// of seconds) — vanishing on click would read as the click not landing.
    func testStartingKeepsTheControlWithProgress() {
        let c = ChatServerStartControl.resolve(status: .starting, hasStartableModel: true)
        XCTAssertEqual(c, .starting)
        XCTAssertEqual(c.title, "Starting…")
        XCTAssertFalse(c.isEnabled)
        XCTAssertFalse(c.isRed, "a control you cannot press must not shout")
    }

    /// Nothing to start ⇒ no button. A disabled red control that never explains
    /// itself is the dead-control class; the pill already says "Select a model".
    func testHiddenWithNothingToStart() {
        XCTAssertEqual(ChatServerStartControl.resolve(status: .stopped, hasStartableModel: false), .hidden)
        XCTAssertEqual(ChatServerStartControl.resolve(status: .error("x"), hasStartableModel: false), .hidden)
    }

    /// `.starting` shows even with no local model selected: that state is only
    /// reachable because something already started it (a LAN pick boots the
    /// server headless), and hiding it mid-load would blink the toolbar.
    func testStartingShowsEvenWithNoLocalSelection() {
        XCTAssertEqual(ChatServerStartControl.resolve(status: .starting, hasStartableModel: false), .starting)
    }

    /// Only `.start` is pressable — the guard against wiring the action to a
    /// state that is already doing the thing.
    func testOnlyStartIsPressable() {
        XCTAssertTrue(ChatServerStartControl.start.isEnabled)
        XCTAssertFalse(ChatServerStartControl.hidden.isEnabled)
        XCTAssertFalse(ChatServerStartControl.starting.isEnabled)
    }
}

/// A media generator lives in the SAME registry as chat models — the image /
/// video / audio panes load one through `prepareGenModel`, and the server sorts
/// its default first, so `modelInfo` (`allModels.first`) can be a model that
/// cannot answer a single chat request.
///
/// Live 2026-08-05: with a media model loaded the chat window's pill named it,
/// dotted GREEN ("loaded and ready to answer") and every chat surface reading
/// `chatModelId` would have sent the turn to it. The picker's LIST was already
/// chat-only — the resolution underneath it was not.
final class ChatModelResolutionTests: XCTestCase {

    private func info(_ id: String, _ caps: [String], loaded: Bool = true) -> ModelInfo {
        APIClient.parseModelInfo(["id": id, "capabilities": caps, "loaded": loaded])
    }

    @MainActor
    func testALoadedMediaModelIsNeverTheChatModel() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let video = info("ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit", ["video"])
        let chat = info("mlx-community/LFM2.5-2.6B-8bit", ["chat"])

        mgr.allModels = [video, chat]
        mgr.modelInfo = video   // the gen flow loaded it; the server sorts it first

        XCTAssertEqual(mgr.chatModelInfo?.name, chat.name)
        XCTAssertEqual(mgr.chatModelId, chat.name, "a chat turn must not be addressed to a video model")
    }

    /// Nothing that can chat ⇒ NOTHING. Naming the generator would earn a
    /// "does not support this media modality" 400, and the pill's dot keys on
    /// nil to stay amber instead of claiming ready.
    @MainActor
    func testAMediaOnlyServerHasNoChatModel() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let image = info("ddalcu/Krea-2-Turbo-MLX-Serve-mixed-4-8", ["image"])
        mgr.allModels = [image]
        mgr.modelInfo = image

        XCTAssertNil(mgr.chatModelInfo)
        XCTAssertNil(mgr.chatModelId)
    }

    /// An UNLOADED chat stub is not "the model answering" — it is a model you
    /// could load. Reporting it would turn the pill's dot green on a server
    /// holding nothing but a generator.
    @MainActor
    func testAnUnloadedChatStubDoesNotStandInForAResidentOne() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        mgr.allModels = [info("ddalcu/Krea-2-Turbo-MLX-Serve-mixed-4-8", ["image"]),
                         info("mlx-community/LFM2.5-2.6B-8bit", ["chat"], loaded: false)]
        mgr.modelInfo = mgr.allModels[0]

        XCTAssertNil(mgr.chatModelInfo)
    }

    /// A headless server sorts no default first: its first row is an unloaded stub.
    @MainActor
    func testAHeadlessServersFirstRowIsNotResident() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        mgr.allModels = [info("ddalcu/Qwen3.8-27B-MLX-Serve-4bit", ["chat"], loaded: false)]
        mgr.modelInfo = mgr.allModels[0]

        XCTAssertNil(mgr.chatModelInfo)
    }

    /// An embedding model is in the registry too (folder indexing loads one)
    /// and is just as unable to hold a conversation.
    @MainActor
    func testAnEmbeddingModelIsNotAChatModelEither() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let embed = info("mlx-community/bge-small-en-v1.5-8bit", ["embeddings"])
        mgr.allModels = [embed]
        mgr.modelInfo = embed

        XCTAssertNil(mgr.chatModelId)
    }

    /// Unchanged where it already worked: a chat model that also takes images
    /// and audio advertises those as INPUTS and is still the chat model, and a
    /// LAN pick still wins over everything local.
    @MainActor
    func testAMultimodalChatModelAndALanPickAreUnaffected() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let gemma = info("mlx-community/gemma-4-e4b-it-4bit", ["chat", "vision", "audio"])
        mgr.allModels = [gemma]
        mgr.modelInfo = gemma
        XCTAssertEqual(mgr.chatModelId, gemma.name)

        // A LAN selection wins even before discovery lands it in `allModels`.
        mgr.lanChatModelId = "big@studio"
        XCTAssertEqual(mgr.chatModelId, "big@studio")
    }

    /// A chat turn names what the picker shows, even before the poll sees it
    /// resident: a headless start answers health before its hot-load lands, and
    /// the bare alias 503'd "No default model configured".
    @MainActor
    func testAChatRequestNamesThePickedModel() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let resident = info("mlx-community/gemma-4-e4b-it-4bit", ["chat"])
        mgr.allModels = [resident]
        XCTAssertEqual(mgr.chatRequestModelId(selectedPath: "/m/org/picked"), "/m/org/picked")
        XCTAssertEqual(mgr.chatRequestModelId(selectedPath: ""), resident.name)

        mgr.lanChatModelId = "big@studio"
        XCTAssertEqual(mgr.chatRequestModelId(selectedPath: "/m/org/picked"), "big@studio")
    }

    /// Pre-Phase-G / GGUF entries report no capabilities at all and still chat
    /// (the same tolerance `slotKind` and `lanAdvertises` already carry).
    @MainActor
    func testAnEntryWithNoCapabilitiesStillCounts() {
        let mgr = ServerManager()
        defer { mgr.lanChatModelId = nil }
        let old = info("some/gguf-model", [])
        mgr.allModels = [old]
        mgr.modelInfo = old
        XCTAssertEqual(mgr.chatModelId, old.name)
    }
}

/// Class guard for the same bug one hop out: every surface that hands a MODEL
/// to something which will chat — the CLI launcher's generated agent configs,
/// the setup instructions, the headless test harness — must resolve it through
/// `chatModelId`/`chatModelInfo`, never `modelInfo` (which is whatever the
/// server loaded last, media generators included). A config baked with a video
/// model's id sends the CLI's first turn to a model that 400s.
final class ChatSurfaceModelSourceTests: XCTestCase {

    private static var sourcesRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()    // MLXCoreTests
            .deletingLastPathComponent()    // Tests
            .deletingLastPathComponent()    // app
            .appendingPathComponent("Sources/MLXServe")
    }

    func testNoChatSurfaceBakesTheRawLoadedModelId() throws {
        let fm = FileManager.default
        let walker = try XCTUnwrap(fm.enumerator(at: Self.sourcesRoot, includingPropertiesForKeys: nil))
        var offenders: [String] = []
        for case let url as URL in walker where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
                // The launcher's own parameter list is where the id is CONSUMED;
                // only the call sites that supply one are being audited.
                guard line.contains("servedModelId:"), line.contains("modelInfo?.name") else { continue }
                offenders.append("\(url.lastPathComponent): \(line.trimmingCharacters(in: .whitespaces))")
            }
        }
        XCTAssertTrue(offenders.isEmpty,
                      "route through server.chatModelId — a media model would be handed to a chat CLI: \(offenders)")
    }

    // MARK: - Apple Intelligence

    /// The on-device model is neither a path nor a peer, so it rides its own
    /// tag — a local folder literally named "apple" must still load locally.
    func testAppleTagRoundTrips() {
        XCTAssertEqual(ChatModelSelection.tag(localPath: "/m", lanChatModelId: nil, apple: true),
                       ChatModelSelection.appleTag)
        XCTAssertEqual(ChatModelSelection.action(for: ChatModelSelection.appleTag), .selectApple)
        XCTAssertEqual(ChatModelSelection.action(for: "apple"), .selectLocal("apple"))
    }

    /// It wins the pill the way a LAN pick does: the local selection is still
    /// set underneath, and naming it would name a model that isn't answering.
    func testApplePillNamesItselfAndNeverLoads() {
        let state = ChatModelSelection.pillState(lanChatModelId: nil, apple: true,
                                                 residentName: "some-resident",
                                                 loadingPath: "/loading",
                                                 selectedPath: "/m", models: [])
        XCTAssertEqual(state.name, AppleFoundationChat.displayName)
        XCTAssertFalse(state.isLoading)
    }
}
