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

    /// Qwen3-Embedding and chat Qwen3 packs both say `qwen3`, so the server's row is what tells them apart.
    func testAPackTheServerListsOnlyForEmbeddingsIsNotChatPickable() throws {
        let commit = "0123456789abcdef0123456789abcdef01234567"
        for dir in ["/m/%@", "/hub/models--mlx-community--%@/snapshots/\(commit)"] {
            func marked(_ repo: String, _ capabilities: [String]?) throws -> LocalModel {
                let pack = LocalModel(
                    id: repo, name: "mlx-community/\(repo)",
                    path: String(format: dir, dir.hasPrefix("/m/") ? "mlx-community/\(repo)" : repo),
                    sizeFormatted: "1 GB", modelType: "qwen3", source: .mlxServe, kind: .base)
                let rows = capabilities.map {
                    [APIClient.parseModelInfo(["id": "mlx-community/\(repo)", "capabilities": $0,
                                               "meta": ["architecture": "qwen3"]])]
                } ?? []
                return try XCTUnwrap(LocalModel.withServedModalities([pack], rows: rows).first)
            }
            let embedder = try marked("Qwen3-Embedding-0.6B-4bit-DWQ", ["embeddings"])
            XCTAssertFalse(embedder.isChatPickable, embedder.path)
            XCTAssertTrue(embedder.isUsable && embedder.isSupportedArchitecture, "My Models still lists it as a working model")
            XCTAssertNil(ModelRowActions.useKind(for: embedder, rows: []), "no Use button loads it as the chat model")

            XCTAssertTrue(try marked("Qwen3-0.6B-4bit", ["chat", "tool_use", "streaming"]).isChatPickable)
            XCTAssertTrue(try marked("Qwen3-0.6B-4bit", ["chat", "embeddings"]).isChatPickable, "it chats too")
            XCTAssertTrue(try marked("Qwen3-0.6B-4bit", nil).isChatPickable, "no row, no verdict")
        }
    }
}
