import XCTest
@testable import MLXCore

/// Classifies media-generation memory failures against the server's live loaded
/// models so the Image and Video panes offer one-click unload + retry only when
/// another local model actually occupies memory.
final class MediaErrorNoticeTests: XCTestCase {

    private func makeModel(
        name: String,
        loaded: Bool = true,
        bytesResident: UInt64 = 0,
        modality: String? = nil,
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
            loaded: loaded,
            bytesResident: bytesResident,
            lanPeer: lanPeer ?? provider,
            provider: provider,
            modality: modality
        )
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
