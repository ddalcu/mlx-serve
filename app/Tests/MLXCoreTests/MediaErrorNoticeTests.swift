import XCTest
@testable import MLXCore

/// Classifies media-generation memory failures against the server's live loaded
/// models so the Image and Video panes offer one-click unload + retry only when
/// another idle local model actually occupies memory.
final class MediaErrorNoticeTests: XCTestCase {

    private func makeModel(
        name: String,
        loaded: Bool = true,
        bytesResident: UInt64 = 0,
        modality: String? = nil,
        capabilities: [String] = [],
        lanPeer: String? = nil,
        provider: String? = nil
    ) -> ModelInfo {
        ModelInfo(
            name: name,
            quantBits: 4,
            layers: 0,
            hiddenSize: 0,
            vocabSize: 0,
            contextLength: 0,
            modelMaxTokens: 0,
            capabilities: capabilities,
            loaded: loaded,
            bytesResident: bytesResident,
            lanPeer: lanPeer ?? provider,
            provider: provider,
            modality: modality
        )
    }

    private struct FakeUnloadError: LocalizedError {
        let detail: String
        var errorDescription: String? { detail }
    }

    // MARK: - Memory failure classification

    func testRecognizesMemoryRefusalMessages() {
        let messages = [
            "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB (16.6 GB DiT + 3.9 GB for 7932 sequence rows) but 12.5 GB is available: use a smaller size, a lower 'min_generation_area' or fewer references",
            "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references",
            "HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB (16.6 GB DiT + 8.4 GB for 12000 sequence rows) but 12.5 GB is available: use a smaller canvas or fewer frames",
            "HTTP 400 from mlx-serve: the 'init_video' encode needs ~10.2 GB (the video VAE and its 256-px tile passes) but 4.0 GB is available",
            "Shot 1 of 3: HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB (16.6 GB DiT + 8.4 GB for 12000 sequence rows) but 12.5 GB is available: use a smaller canvas or fewer frames",
            "HTTP 400 from mlx-serve: 2048x1024 needs ~3.0 GB of GPU memory but 1.0 GB is free: shrink 'size' or unload another model",
            "HTTP 400 from mlx-serve: this canvas needs more GPU memory than is free: shrink 'size'",
            "HTTP 400 from mlx-serve: this edit's working set (references + target) needs more GPU memory than is free — lower 'ref_resolution' or the reference count, or shrink 'size'",
            "HTTP 503 from mlx-serve: Not enough memory to load model: it would exceed the resident-model budget and no loaded model can be evicted.",
            #"HTTP 503 from mlx-serve: {"error":{"message":"Not enough free memory to load model: weights + warmup headroom exceed what is currently available.","type":"out_of_memory"}}"#,
            "out of memory",
            "HTTP 500 from mlx-serve: Model load failed: OutOfMemory",
            "[METAL] Command buffer execution failed: Insufficient Memory. at array.cpp:352",
        ]
        for msg in messages {
            XCTAssertTrue(MediaErrorNotice.isMemoryFailure(msg), "missed memory error: \(msg)")
        }
    }

    func testIgnoresNonMemoryErrors() {
        let messages = [
            "Prompt is empty.",
            "Model ddalcu/MiniMax-H3-Image-4bit is not downloaded. Download it first.",
            "HTTP 400 from mlx-serve: could not decode reference 1 (PNG/JPEG/WebP supported)",
            "HTTP 400 from mlx-serve: this pack is a distilled student that runs exactly 6 steps — omit 'steps' or send 6",
            "HTTP 400 from mlx-serve: invalid JSON body",
            "HTTP 503 from mlx-serve: The GPU context was lost (a CUDA kernel faulted, or Metal stopped taking this process's work after GPU errors) and every GPU call now fails. Restart the server; the server log names the first error.",
            "HTTP 503 from mlx-serve: The GPU timed out while loading the model, as it can while macOS makes room in memory. Retry the request; the next one loads it again.",
            "Server returned no image data.",
            "HTTP 500 from mlx-serve: Failed to load model: FileNotFound",
        ]
        for msg in messages {
            XCTAssertFalse(MediaErrorNotice.isMemoryFailure(msg), "false positive on: \(msg)")
        }
    }

    func testPlainOOMStillMarksIsMemoryFailureWithoutOtherModels() {
        let raw = "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB but 12.5 GB is available"
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false
        )
        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)

        let nonMem = MediaErrorNotice.plain("HTTP 400 from mlx-serve: invalid JSON body")
        XCTAssertFalse(nonMem.isMemoryFailure)
        XCTAssertFalse(nonMem.canUnloadAndRetry)
    }

    // MARK: - Resolution against live models

    func testSingleOtherLoadedModelProducesUnloadNotice() {
        let raw = "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB (16.6 GB DiT + 3.9 GB for 7932 sequence rows) but 12.5 GB is available: use a smaller size, a lower 'min_generation_area' or fewer references"
        let chat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_609_365_913)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["Qwen3.8-27B-MLX-Serve-4bit"])
        XCTAssertEqual(notice.rawMessage, raw)
        let prettyChat = ModelDisplayName.pretty(chat.name)
        XCTAssertTrue(notice.displayMessage.contains("\(prettyChat) (16.4 GB)"), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains("currently loaded in memory"))
    }

    func testMultipleOtherLoadedModelsOfAnyKindAreSortedLargestFirst() {
        let raw = "HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB but 12.5 GB is available"
        let embed = makeModel(name: "bge-small-en", loaded: true, bytesResident: 134_217_728, modality: nil)
        let chat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_609_365_913)
        let image = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [embed, image, chat],
            requestedRepo: "ddalcu/MiniMax-H3-4bit",
            requestedDirBasename: "MiniMax-H3-4bit",
            loadedModelId: nil,
            isRemote: false
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, [
            "Qwen3.8-27B-MLX-Serve-4bit",
            "FLUX.2-klein-9B-4bit",
            "bge-small-en",
        ])
        XCTAssertTrue(notice.displayMessage.contains("other models ("))
        let prettyChat = ModelDisplayName.pretty(chat.name)
        let prettyImage = ModelDisplayName.pretty(image.name)
        XCTAssertTrue(notice.displayMessage.contains("\(prettyChat) (16.4 GB), \(prettyImage) (5.8 GB)"), notice.displayMessage)
    }

    func testExcludesRequestedModelWhenStillResident() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let selfByRepo = makeModel(name: "ddalcu/MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByBase = makeModel(name: "MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByPath = makeModel(name: "/models/MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByLoadedId = makeModel(name: "custom-alias", loaded: true, bytesResident: 17_000_000_000, modality: "image")

        for candidate in [selfByRepo, selfByBase, selfByPath, selfByLoadedId] {
            let notice = MediaErrorNotice.resolve(
                message: raw,
                models: [candidate],
                requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
                requestedDirBasename: "MiniMax-H3-Image-4bit",
                loadedModelId: candidate.name == "custom-alias" ? "custom-alias" : nil,
                isRemote: false
            )
            XCTAssertTrue(notice.isMemoryFailure)
            XCTAssertFalse(notice.canUnloadAndRetry, "must not treat requested model \(candidate.name) as another model")
            XCTAssertEqual(notice.displayMessage, raw)
        }
    }

    func testIgnoresUnloadedStubsAndRemoteModels() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let unloaded = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: false, bytesResident: 0)
        let lan = makeModel(name: "Qwen3.8-27B@studio", loaded: true, bytesResident: 17_000_000_000, lanPeer: "studio")
        let provider = makeModel(name: "gpt-5@openai", loaded: true, bytesResident: 0, provider: "openai")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [unloaded, lan, provider],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testRemoteGenerationDoesNotOfferLocalUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let localChat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_000_000_000)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [localChat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: true
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testNonMemoryFailureKeepsVerbatimMessageEvenWhenOtherModelsAreLoaded() {
        let raw = "HTTP 400 from mlx-serve: could not decode reference 1 (PNG/JPEG/WebP supported)"
        let localChat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_000_000_000)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [localChat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false
        )

        XCTAssertFalse(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testOmitsSizeParentheticalWhenBytesResidentIsUnknownOrTiny() {
        let raw = "out of memory"
        let unknown = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 0)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [unknown],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(unknown.name)), notice.displayMessage)
        XCTAssertFalse(notice.displayMessage.contains("GB"))
    }

    // MARK: - Serving-model protection

    func testServingModelIsSkippedAndExplainedInsteadOfOfferedForUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .known(busy: true, models: ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.otherModels.isEmpty)
        XCTAssertEqual(notice.busyModels.map(\.id), ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        XCTAssertTrue(notice.displayMessage.contains("currently serving a request"), notice.displayMessage)
    }

    func testMixedServingAndIdleModelsOnlyOffersIdleModelForUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let flux = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat, flux],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .known(busy: true, models: ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["FLUX.2-klein-9B-4bit"])
        XCTAssertEqual(notice.busyModels.map(\.id), ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(flux.name)), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(chat.name)), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains("will not be unloaded"), notice.displayMessage)
    }

    func testLegacyServerBusyWithoutSessionsSkipsChatModel() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .known(busy: true, models: [])
        )

        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.busyModels.map(\.id), ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
    }

    func testUnknownServingStatusFailsClosedInResolveAndUnload() async {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .unknown
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.otherModels.isEmpty)
        XCTAssertTrue(notice.busyModels.isEmpty)
        XCTAssertEqual(notice.displayMessage, raw)

        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            [chat.name],
            serving: { .unknown },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(outcome, .servingStatusUnknown)
        XCTAssertTrue(attempted.isEmpty)
        XCTAssertTrue(MediaErrorNotice.unknownServingStatusMessage().contains("Couldn't verify"))
    }

    func testThroughputSnapshotParsesActiveServingModelsAndIgnoresCached() {
        let json: [String: Any] = [
            "gauges": ["requests_running": 1, "requests_waiting": 0, "requests_prefilling": 0],
            "sessions": [
                ["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"],
                ["model": "ddalcu/Gemma-4-12B-4bit", "phase": "cached"],
                ["model": "ddalcu/Qwen3.8-27B-4bit", "phase": "prefill"],
            ],
        ]
        let snap = ThroughputSnapshot.parse(json, at: 100)
        XCTAssertTrue(snap.busy)
        XCTAssertEqual(snap.servingModels, [
            "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit",
            "ddalcu/Qwen3.8-27B-4bit",
        ])
    }

    // MARK: - unloadModels outcomes

    func testUnloadModelsCompletesWhenAllIdsSucceed() async {
        var unloaded: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(["m1", "m2"]) { id in
            unloaded.append(id)
        }
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(unloaded, ["m1", "m2"])
    }

    func testUnloadModelsReportsPartialFailureExplicitly() async {
        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(["m1", "m2", "m3"]) { id in
            attempted.append(id)
            if id == "m2" {
                throw FakeUnloadError(detail: "HTTP 500 from mlx-serve: Model unload failed")
            }
        }
        XCTAssertEqual(attempted, ["m1", "m2", "m3"])
        XCTAssertEqual(outcome, .failed(failedIds: ["m2"], detail: "HTTP 500 from mlx-serve: Model unload failed"))
        let msg = MediaErrorNotice.unloadFailureMessage(failedIds: ["m2"], detail: "HTTP 500 from mlx-serve: Model unload failed")
        XCTAssertTrue(msg.contains(ModelDisplayName.pretty("m2")), msg)
        XCTAssertTrue(msg.contains("HTTP 500"), msg)
    }

    @MainActor
    func testUnloadModelsStopsImmediatelyOnCancellation() async {
        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(["m1", "m2", "m3"]) { id in
            attempted.append(id)
            if id == "m1" { throw CancellationError() }
        }
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertEqual(attempted, ["m1"])

        var attemptedURL: [String] = []
        let urlOutcome = await MediaErrorNotice.unloadModels(["m1", "m2"]) { id in
            attemptedURL.append(id)
            throw URLError(.cancelled)
        }
        XCTAssertEqual(urlOutcome, .cancelled)
        XCTAssertEqual(attemptedURL, ["m1"])

        let task = Task {
            await MediaErrorNotice.unloadModels(["m1", "m2"]) { _ in
                XCTFail("must not unload when task is already cancelled")
            }
        }
        task.cancel()
        let cancelledOutcome = await task.value
        XCTAssertEqual(cancelledOutcome, .cancelled)
    }

    func testUnloadModelsRefusesUpfrontWhenTargetIsServing() async {
        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "FLUX.2-klein-9B-4bit"],
            serving: { .known(busy: true, models: ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"]) },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(outcome, .skippedBusy(["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"]))
        XCTAssertTrue(attempted.isEmpty)
        let msg = MediaErrorNotice.busyUnloadMessage(busyIds: ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        XCTAssertTrue(msg.contains("currently serving a request"), msg)

        let legacyOutcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: { .known(busy: true, models: []) },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(legacyOutcome, .skippedBusy(["m1", "m2"]))
        XCTAssertTrue(attempted.isEmpty)
        let pluralMsg = MediaErrorNotice.busyUnloadMessage(busyIds: ["m1", "m2"])
        XCTAssertTrue(pluralMsg.contains("currently serving requests"), pluralMsg)
    }

    // MARK: - Single vs storyboard replay

    @MainActor
    func testVideoServiceRecordsAndReplaysSingleVsStoryboardTarget() {
        let service = VideoGenService()
        let server = ServerManager()
        var model = VideoModelPreset.all.first!
        model.repo = "test-org/nonexistent-video-model"
        let req = VideoGenRequest(
            model: model,
            prompt: "",
            seed: 42,
            width: 768,
            height: 512,
            numFrames: 25,
            fps: 24,
            mode: .oneStage,
            steps: 8,
            cfgScale: 3.0,
            stgScale: 1.0,
            keepResident: false
        )
        let retryable = MediaErrorNotice(
            rawMessage: "out of memory",
            isMemoryFailure: true,
            otherModels: [.init(id: "chat-a", displayName: "Chat A", bytesResident: 1_000_000_000)],
            busyModels: []
        )

        // Single run records `.single`.
        service.generate(req, server: server)
        guard let singlePlan = VideoGenService.retryAction(phase: .failed(retryable), lastTarget: service.lastTarget) else {
            return XCTFail("expected single retry plan")
        }
        XCTAssertEqual(singlePlan.unloadIds, ["chat-a"])
        if case .single(let r) = singlePlan.target {
            XCTAssertEqual(r.seed, 42)
            XCTAssertEqual(r.width, 768)
        } else {
            XCTFail("expected .single target")
        }

        // Storyboard run records `.storyboard` with shots and peers intact.
        let shots: [(prompt: String, frames: Int, endFrame: String?, machine: String?)] = [
            ("Shot one", 25, nil, nil),
            ("Shot two", 33, "/tmp/join.png", "studio"),
        ]
        let peers = [RenderDevice(modelId: "h3@studio", peer: "studio")]
        service.generateStoryboard(req, shots: shots, peers: peers, server: server)
        guard let boardPlan = VideoGenService.retryAction(phase: .failed(retryable), lastTarget: service.lastTarget) else {
            return XCTFail("expected storyboard retry plan")
        }
        XCTAssertEqual(boardPlan.unloadIds, ["chat-a"])
        if case .storyboard(let base, let savedShots, let savedPeers) = boardPlan.target {
            XCTAssertEqual(base.seed, 42)
            XCTAssertEqual(savedShots.count, 2)
            XCTAssertEqual(savedShots[1].prompt, "Shot two")
            XCTAssertEqual(savedShots[1].frames, 33)
            XCTAssertEqual(savedShots[1].endFrame, "/tmp/join.png")
            XCTAssertEqual(savedPeers.map(\.modelId), ["h3@studio"])
        } else {
            XCTFail("expected .storyboard target")
        }

        // Non-retryable failure and non-failed phases return nil.
        XCTAssertNil(VideoGenService.retryAction(phase: .failed(.plain("out of memory")), lastTarget: service.lastTarget))
        XCTAssertNil(VideoGenService.retryAction(phase: .idle, lastTarget: service.lastTarget))
        XCTAssertNil(VideoGenService.retryAction(phase: .failed(retryable), lastTarget: nil))
    }

    @MainActor
    func testImageServiceRecordsAndReplaysLastRequest() {
        let service = ImageGenService()
        let server = ServerManager()
        var model = ImageModelPreset.all.first!
        model.repo = "test-org/nonexistent-image-model"
        let req = ImageGenRequest(
            model: model,
            prompt: "",
            seed: 7,
            width: 1024,
            height: 1024,
            steps: 6,
            keepResident: false
        )
        let retryable = MediaErrorNotice(
            rawMessage: "out of memory",
            isMemoryFailure: true,
            otherModels: [.init(id: "chat-a", displayName: "Chat A", bytesResident: 1_000_000_000)],
            busyModels: []
        )

        service.generate(req, server: server)
        guard let plan = ImageGenService.retryAction(phase: .failed(retryable), lastRequest: service.lastRequest) else {
            return XCTFail("expected image retry plan")
        }
        XCTAssertEqual(plan.request.seed, 7)
        XCTAssertEqual(plan.unloadIds, ["chat-a"])
        XCTAssertNil(ImageGenService.retryAction(phase: .failed(.plain("out of memory")), lastRequest: service.lastRequest))
        XCTAssertNil(ImageGenService.retryAction(phase: .idle, lastRequest: service.lastRequest))
    }

    // MARK: - Localization

    func testLocalizationEntriesExistInChineseAndKoreanCatalogs() throws {
        let resources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/Resources")
        let keys = [
            "Not enough memory",
            "Unload other models and retry",
            "Unloading other models…",
            "Not enough memory to start generation because %@ is currently loaded in memory. Unload it to free memory and retry.",
            "Not enough memory to start generation because other models (%@) are currently loaded in memory. Unload them to free memory and retry.",
            "Not enough memory to start generation because %@ is currently serving a request. Wait for it to finish, then unload it and retry.",
            "Not enough memory to start generation because other models (%@) are currently serving requests. Wait for them to finish, then unload them and retry.",
            "Skipped unloading %@ because it is currently serving a request. Wait for it to finish and retry.",
            "Skipped unloading %@ because they are currently serving requests. Wait for them to finish and retry.",
            "Couldn't verify whether other models are currently serving requests. Unload them manually from the menu bar and retry.",
            "%@ is currently serving a request and will not be unloaded.",
            "%@ are currently serving requests and will not be unloaded.",
            "Couldn't unload %@.",
            "Couldn't unload %@: %@",
        ]
        for lproj in ["zh-Hans.lproj", "ko.lproj"] {
            let bundle = try XCTUnwrap(Bundle(url: resources.appendingPathComponent(lproj)))
            for key in keys {
                XCTAssertNotEqual(bundle.localizedString(forKey: key, value: nil, table: nil), key,
                                  "\(lproj) missing translation for: \(key)")
            }
        }
    }
}
