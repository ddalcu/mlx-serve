import XCTest
@testable import MLXCore

/// Chat-model pickers (tray menu, task sheet, auto-select) must only offer
/// models loadable as the server's primary CHAT model. Media checkpoints
/// (LTX "AudioVideo", FLUX/Krea/TTS) and non-chat models ("vit" image
/// classifiers, "bert" embeddings encoders) live under
/// `~/.mlx-serve/models` as gen-pane / RAG dependencies — they carry a
/// config.json + safetensors so discovery classifies them `.base`, but
/// selecting one in the tray and pressing Start can only fail (or serve
/// no chat endpoint at all).
final class LocalModelPickerTests: XCTestCase {
    private func model(_ modelType: String, kind: ModelKind = .base) -> LocalModel {
        LocalModel(
            id: "test:\(modelType)", name: modelType, path: "/tmp/\(modelType)",
            sizeFormatted: "1 GB", modelType: modelType, source: .mlxServe, kind: kind
        )
    }

    func testMediaAndNonChatModelsAreNotChatPickable() {
        // LTX-Video ("AudioVideo"), a "vit" image classifier,
        // the other media archs, and embeddings-only encoders must never be
        // offered by a chat-model picker. Strings are the exact model_type
        // values from real ~/.mlx-serve/models checkpoints.
        for mt in ["AudioVideo", "vit", "flux2-klein-4b", "krea2_turbo", "qwen3_tts", "moss_tts_nano", "bert", "embedding_gemma2", "qwen3_asr", "qwen3_forced_aligner", "nemotron_diarization", "hunyuan3d_2_1", "hunyuan3d_2_1_paint", "acestep"] {
            XCTAssertFalse(model(mt).isChatPickable, "\"\(mt)\" must not be chat-pickable")
        }
    }

    func testChatModelsRemainPickable() {
        for mt in ["gemma4", "gemma3_text", "qwen3_5_moe", "gguf", "deepseek_v4"] {
            XCTAssertTrue(model(mt).isChatPickable, "\"\(mt)\" must stay chat-pickable")
        }
    }

    func testDrafterIsNeverChatPickable() {
        // Drafters pair with a base model via --drafter; not loadable alone.
        XCTAssertFalse(model("gemma4_assistant", kind: .drafter).isChatPickable)
    }

    func testUnparseableConfigIsNotChatPickable() {
        // parseConfigMetadata defaults modelType to "unknown" when config.json
        // is missing/garbled — such a dir can't load, so don't offer it.
        XCTAssertFalse(model("unknown").isChatPickable)
    }

    /// Every pack here names a chat `model_type`, and no server is running to ask.
    @MainActor
    func testEmbeddingPacksOnDiskAreNeverOfferedOrAutoSelected() throws {
        let fm = FileManager.default
        let root = NSTemporaryDirectory() + "embedders-\(UUID().uuidString)"
        defer { try? fm.removeItem(atPath: root) }
        func pack(_ dir: String, config: String = #"{"model_type":"qwen3"}"#, sidecar: Bool = false) throws -> String {
            let path = "\(root)/\(dir)"
            try fm.createDirectory(atPath: path + "/1_Pooling", withIntermediateDirectories: true)
            fm.createFile(atPath: path + "/config.json", contents: Data(config.utf8))
            fm.createFile(atPath: path + "/model.safetensors", contents: Data(count: Int(DownloadManager.minimumWeightBytes)))
            if sidecar { fm.createFile(atPath: path + "/1_Pooling/config.json", contents: Data("{}".utf8)) }
            return path
        }
        func scan(_ repo: String, config: String = #"{"model_type":"qwen3"}"#, sidecar: Bool = false) throws -> LocalModel {
            let path = try pack("models/\(repo)", config: config, sidecar: sidecar)
            return try XCTUnwrap(DownloadManager.makeLocalModels(atDir: path, displayName: repo, idKey: repo, source: .mlxServe).first)
        }
        let commit = "0123456789abcdef0123456789abcdef01234567"
        for repo in ["Qwen3-Embedding-4B-4bit-DWQ", "Qwen3-4B-4bit"] {
            _ = try pack("hub/models--mlx-community--\(repo)/snapshots/\(commit)")
            try fm.createDirectory(atPath: "\(root)/hub/models--mlx-community--\(repo)/refs", withIntermediateDirectories: true)
            fm.createFile(atPath: "\(root)/hub/models--mlx-community--\(repo)/refs/main", contents: Data(commit.utf8))
        }
        let hub = DownloadManager.discoverHuggingFaceModels(in: root + "/hub")
        XCTAssertEqual(hub.count, 2)
        let embedders = try [
            scan("mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"),
            scan("acme/renamed", sidecar: true),
            scan("acme/declared", config: #"{"model_type":"qwen3","pooling_mode":"last_token"}"#),
            scan("mlx-community/embeddinggemma-300m-4bit", config: #"{"model_type":"gemma3_text","use_bidirectional_attention":true}"#),
            scan("acme/null-inside", config: #"{"model_type":"gemma3_text","text_config":{"use_bidirectional_attention":null},"use_bidirectional_attention":true}"#),
        ] + hub.filter { $0.name.contains("Embedding") }
        let chats = try [
            scan("mlx-community/Qwen3-0.6B-4bit"),
            scan("embedding-lab/Qwen3-8B-4bit"),
            scan("acme/Llama-embedding-notes", config: #"{"model_type":"llama"}"#),
            scan("acme/number-not-bool", config: #"{"model_type":"gemma3_text","use_bidirectional_attention":1}"#),
        ] + hub.filter { !$0.name.contains("Embedding") }

        for m in embedders {
            XCTAssertFalse(m.isChatPickable, m.path)
            XCTAssertTrue(m.isUsable && m.isSupportedArchitecture, "My Models still lists \(m.name) as a working model")
            XCTAssertNil(ModelRowActions.useKind(for: m, rows: []), m.name)
        }
        for m in chats { XCTAssertTrue(m.isChatPickable, m.path) }

        _ = NSApplication.shared
        let saved = UserDefaults.standard.string(forKey: "selectedModelPath")
        defer { UserDefaults.standard.set(saved, forKey: "selectedModelPath") }
        let app = AppState(startServerAtLaunch: false)
        app.selectedModelPath = embedders[0].path
        app.localModels = embedders + chats
        app.repairModelSelection()
        XCTAssertEqual(app.selectedModelPath, chats[0].path)
        app.localModels = embedders
        app.repairModelSelection()
        XCTAssertEqual(app.selectedModelPath, "")
    }
}
