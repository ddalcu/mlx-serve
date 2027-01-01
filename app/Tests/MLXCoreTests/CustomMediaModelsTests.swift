import XCTest
@testable import MLXCore

/// Custom (user-added) media models: any checkpoint the server discovers in a
/// model root with a supported media arch shows up in its pane's picker as an
/// "On This Mac" row, synthesized from the matching family preset — same knobs
/// and capability declarations, its own id/repo. The source of truth is
/// `/v1/models` (`ServerManager.allModels`), the same list the LAN rows read.
final class CustomMediaModelsTests: XCTestCase {

    private func info(_ name: String, arch: String, caps: [String],
                      lan: String? = nil, modality: String? = nil,
                      bytesOnDisk: UInt64? = nil) -> ModelInfo {
        ModelInfo(name: name, quantBits: 4, layers: 0, hiddenSize: 0,
                  vocabSize: 0, contextLength: 0, modelMaxTokens: 0,
                  architecture: arch, capabilities: caps, bytesOnDisk: bytesOnDisk,
                  lanPeer: lan, modality: modality)
    }

    func testDrama3CustomPackUsesItsOwnSizeForMemoryWarnings() throws {
        let custom = info("local/narrator", arch: "fish_drama3", caps: ["audio"], bytesOnDisk: 72_400_000_000)
        let preset = try XCTUnwrap(CustomMediaModels.audioPreset(for: custom.name, from: [custom]))
        XCTAssertEqual(preset.approxDownloadGB, 72.4, accuracy: 0.1)
        XCTAssertGreaterThan(preset.approxRAMGB, 72)
        XCTAssertTrue(preset.requiresReferenceTranscript)
    }

    func testDrama3WeightLayouts() throws {
        let repo = "other/narrator"
        let component = try XCTUnwrap(CustomMediaModels.bundle(arch: "fish_drama3", repoId: repo)).components[0]
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let dir = root.appendingPathComponent(repo)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        func write(_ path: String, _ data: String = "test") throws {
            try Data(data.utf8).write(to: dir.appendingPathComponent(path))
        }
        func remove(_ path: String) throws { try FileManager.default.removeItem(at: dir.appendingPathComponent(path)) }
        func ready() -> Bool { DownloadManager.componentReady(component, modelsRoot: root.path) }
        try write("config.json", #"{"model_type":"fish_drama3"}"#)
        for name in ["tokenizer.json", "codec.safetensors"] { try write(name) }
        XCTAssertFalse(ready())
        XCTAssertFalse(DownloadManager.holdsCompleteMediaPack(dir.path))
        try write("model.safetensors")
        XCTAssertTrue(ready())
        let index = "model.safetensors.index.json"
        try write(index, #"{"weight_map":{"a":"part-a.safetensors","b":"part-b.safetensors"}}"#)
        try write("part-a.safetensors")
        XCTAssertFalse(ready(), "A stray monolith cannot mask an incomplete index")
        try write("part-b.safetensors")
        XCTAssertTrue(ready())
        try write(index, #"{"weight_map":{}}"#)
        XCTAssertFalse(ready())
        for name in [index, "part-a.safetensors", "part-b.safetensors", "model.safetensors"] { try remove(name) }
        try write("model-00001-of-00002.safetensors")
        XCTAssertFalse(ready())
        try write("model-00002-of-00002.safetensors")
        XCTAssertTrue(ready())
        try remove("model-00001-of-00002.safetensors")
        try remove("model-00002-of-00002.safetensors")
        try write("model-00001.safetensors")
        XCTAssertFalse(ready())
        PackSource(repo: repo, numberedShards: 3).write(dir: dir.path)
        try write("model-00002.safetensors")
        XCTAssertFalse(ready())
        try write("model-00003.safetensors")
        XCTAssertTrue(ready())
        XCTAssertTrue(DownloadManager.holdsCompleteMediaPack(dir.path))
        try remove("model-00002.safetensors")
        XCTAssertFalse(ready())
    }

    func testDrama3DiscoveryAndRequiredFiles() throws {
        let arch = "fish_drama3"
        XCTAssertEqual(MediaModality(modelType: arch), .voice)
        XCTAssertTrue(discoverableMediaModelType(arch))
        XCTAssertEqual(DownloadManager.requiredMediaMarker(modelType: arch), "codec.safetensors")
        let prefix = "mlx-community/fish-audio-drama-3-"
        let local = "zealerx/drama-3-mlx-4bit"
        let models = [local, prefix + "4bit", prefix + "bf16"].map {
            info($0, arch: arch, caps: ["audio"], modality: "speech")
        }
        let presets = CustomMediaModels.audioPresets(from: models)
        XCTAssertEqual(presets.map(\.repo), [local])
        var settings = AudioGenSettings()
        settings.modelId = local
        XCTAssertTrue(settings.resolvedModel(models: models).requiresReferenceTranscript)
        settings.modelId = "lan:\(local)@studio"
        let peer = info("\(local)@studio", arch: arch, caps: ["audio"], lan: "studio", modality: "speech")
        XCTAssertTrue(settings.resolvedModel(models: [peer]).requiresReferenceTranscript)
        for (repo, count) in [(prefix + "4bit", 6), (prefix + "bf16", 16), (local, 6)] {
            let preset = try XCTUnwrap((AudioModelPreset.allIncludingVoiceOnly + presets).first { $0.repo == repo })
            XCTAssertTrue(VoiceGenInputs.showsReference(preset))
            let component = preset.bundle.components[0]
            let files = ["config.json", "tokenizer.json", "codec.safetensors"] +
                (1...count).map { String(format: "model-%05d.safetensors", $0) }
            let tree = files.map { HFSearchService.TreeFileEntry(path: $0, size: 10) }
            let entries = files.map { ["path": $0, "type": "file"] }
            let downloads = DownloadManager.selectNeededFiles(from: entries, selection: preset.bundle.components[0].selection)
            XCTAssertEqual(downloads.map { $0.0 }, files)
            XCTAssertTrue(HFSearchService.mediaStructureSatisfied(component: component, files: tree))
            for missing in ["config.json", "codec.safetensors", "tokenizer.json", "model-00001.safetensors"] {
                XCTAssertFalse(HFSearchService.mediaStructureSatisfied(component: component, files: tree.filter { $0.path != missing }))
            }
            XCTAssertFalse(HFSearchService.mediaStructureSatisfied(component: component, files: Array(tree.dropLast())))
        }
    }

    func testLocalPhononPacksAppearOnceAndRestoreTheirOwnBundle() throws {
        let ids = ["gradium/phonon-40m-en", "gradium/phonon-40m-multilingual"]
        let models = (ids + [AudioModelPreset.phonon31M.repo]).map {
            info($0, arch: "gradium_phonon_tts", caps: ["audio"])
        } + [info(AudioModelPreset.kokoro82M.repo, arch: "kokoro", caps: ["audio"])]
        XCTAssertEqual(CustomMediaModels.audioPresets(from: models).map(\.id), ids)
        for id in ids {
            var settings = AudioGenSettings()
            settings.modelId = id
            let preset = settings.resolvedModel(models: models)
            XCTAssertEqual(preset.repo, id)
            XCTAssertFalse(preset.supportsCloning)
            XCTAssertEqual(preset.bundle.primaryRepo, id)
            XCTAssertEqual(preset.bundle.components[0].readyMarkers, AudioModelPreset.phonon31M.bundle.components[0].readyMarkers)
            XCTAssertNil(AudioGenRequest.clonableReference(.init(model: preset, text: "hi", refAudioPath: "/tmp/old.wav")))
        }
    }

    // MARK: - Arch → family mapping

    /// Every media arch the server serves maps to the family preset whose
    /// capability declarations describe that backend — and nothing else does.
    func testEverySupportedMediaArchMapsToItsOwnFamilyPreset() {
        let models = [
            info("me/flux-finetune", arch: "flux2-klein-4b", caps: ["image"]),
            info("me/flux-big", arch: "flux2-klein-9b", caps: ["image"]),
            info("me/krea-custom", arch: "krea2_turbo", caps: ["image"]),
            info("me/Mage-Flow-Custom", arch: "mage_flow", caps: ["image"]),
            info("me/ltx-finetune", arch: "AudioVideo", caps: ["video"]),
            info("me/h3-requant", arch: "minimax_h3", caps: ["video"]),
            info("me/tts-finetune", arch: "qwen3_tts", caps: ["audio"]),
            info("me/ming-requant", arch: "dense", caps: ["audio"]),
            info("me/kokoro-custom", arch: "kokoro", caps: ["audio"]),
            info("me/acestep-custom", arch: "acestep", caps: ["audio", "music"]),
            info("me/mesh-custom", arch: "hunyuan3d_2_1", caps: ["3d"]),
            info("me/chat-model", arch: "gemma4", caps: ["chat"]),
        ]

        let images = CustomMediaModels.imagePresets(from: models)
        XCTAssertEqual(images.map(\.id),
                       ["me/Mage-Flow-Custom", "me/flux-big", "me/flux-finetune", "me/krea-custom"])
        XCTAssertEqual(images.first { $0.id == "me/flux-finetune" }?.variant, .flux2Klein4B)
        XCTAssertEqual(images.first { $0.id == "me/flux-big" }?.variant, .flux2Klein9B)
        XCTAssertEqual(images.first { $0.id == "me/krea-custom" }?.variant, .krea2Turbo)
        XCTAssertEqual(images.first { $0.id == "me/Mage-Flow-Custom" }?.variant, .mageFlowTurbo)

        let videos = CustomMediaModels.videoPresets(from: models)
        XCTAssertEqual(videos.map(\.id), ["me/h3-requant", "me/ltx-finetune"])
        XCTAssertEqual(videos.first { $0.id == "me/ltx-finetune" }?.backend, .ltx)
        XCTAssertEqual(videos.first { $0.id == "me/h3-requant" }?.backend, .minimaxH3)
        // A custom H3 is treated as the FL2VA family: `tasks` (the ref2va
        // discriminator) is a config fact /v1/models doesn't carry, and
        // reference fields sent to an fl2va DiT are the 400 class.
        XCTAssertEqual(videos.first { $0.id == "me/h3-requant" }?.supportsReferences, false)

        // Music and speech both advertise audio and use separate endpoints.
        XCTAssertEqual(CustomMediaModels.audioPresets(from: models).map(\.id),
                       ["me/kokoro-custom", "me/ming-requant", "me/tts-finetune"])
        XCTAssertEqual(CustomMediaModels.musicPresets(from: models).map(\.id),
                       ["me/acestep-custom"])
        XCTAssertEqual(CustomMediaModels.meshPresets(from: models).map(\.id),
                       ["me/mesh-custom"])
    }

    func testATrellis2PackOnDiskJoinsThe3DPaneAsItsOwnFamily() {
        let models = [
            info("me/trellis2-local", arch: "trellis2", caps: ["3d"]),
            info("me/mesh-custom", arch: "hunyuan3d_2_1", caps: ["3d"]),
        ]
        let presets = CustomMediaModels.meshPresets(from: models)
        XCTAssertEqual(presets.map(\.id), ["me/mesh-custom", "me/trellis2-local"])
        XCTAssertEqual(presets.first { $0.id == "me/trellis2-local" }?.family, .trellis2)
        XCTAssertEqual(presets.first { $0.id == "me/mesh-custom" }?.family, .hunyuan3d)
        // The download bundle follows the family: its markers are the pack's own files.
        let b = CustomMediaModels.bundle(arch: "trellis2", repoId: "me/trellis2-local")
        XCTAssertTrue(b?.components[0].readyMarkers.contains("pipeline.json") ?? false)
        XCTAssertFalse(b?.components[0].readyMarkers.contains("dit.safetensors") ?? true)
    }

    func testAnIdolPackOnDiskJoinsThe3DPaneAsItsOwnFamily() {
        let models = [info("me/idol-local", arch: "idol", caps: ["3d"])]
        XCTAssertEqual(CustomMediaModels.meshPresets(from: models).first?.family, .idol)
        let markers = CustomMediaModels.bundle(arch: "idol", repoId: "me/idol-local")?.components[0].readyMarkers
        XCTAssertEqual(markers?.contains("vae/model.safetensors"), true)
        XCTAssertEqual(markers?.contains("birefnet.safetensors"), true)
    }

    func testAPixal3DPackOnDiskJoinsThe3DPaneAsItsOwnFamily() {
        let models = [info("me/pixal3d-local", arch: "pixal3d", caps: ["3d"])]
        XCTAssertEqual(CustomMediaModels.meshPresets(from: models).first?.family, .pixal3d)
        let markers = CustomMediaModels.bundle(arch: "pixal3d", repoId: "me/pixal3d-local")?.components[0].readyMarkers
        XCTAssertTrue(markers?.contains("naf/model.safetensors") ?? false)
    }

    func testTrellis2BundleReadsReadyOnlyWithTheFilesTheServerNeeds() {
        let b = Model3DModelPreset.trellis2Family.asCustom(id: "me/t2").bundle
        XCTAssertEqual(b.components.count, 1)
        let comp = b.components[0]
        XCTAssertTrue(comp.selection.recursive)
        // The server's own completeness marker, the gated encoder and the 1024 cascade.
        for marker in ["pipeline.json",
                       "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
                       "dinov3/model.safetensors",
                       "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
                       "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
                       "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
                       "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
                       "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
                       "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"] {
            XCTAssertTrue(comp.readyMarkers.contains(marker), "missing readyMarker \(marker)")
        }
    }

    /// The server gates Mage-Flow edit capability on the DIRECTORY NAME
    /// (`dirIsEdit`: "mage-flow-edit"/"mageflow-edit", case-insensitive) — the
    /// checkpoints are byte-identical, so the id is the only signal. The
    /// synthesized preset must mirror that or the pane offers edit controls
    /// the server won't honor (or hides ones it would).
    func testMageFlowEditIsKeyedOnTheDirNameLikeTheServer() {
        let models = [
            info("me/My-Mage-Flow-Edit-4bit", arch: "mage_flow", caps: ["image"]),
            info("me/mageflow-edit-tuned", arch: "mageflow", caps: ["image"]),
            info("me/mage-flow-plain", arch: "mage_flow", caps: ["image"]),
        ]
        let presets = CustomMediaModels.imagePresets(from: models)
        XCTAssertEqual(presets.first { $0.id == "me/My-Mage-Flow-Edit-4bit" }?.variant, .mageFlowEditTurbo)
        XCTAssertEqual(presets.first { $0.id == "me/mageflow-edit-tuned" }?.variant, .mageFlowEditTurbo)
        XCTAssertEqual(presets.first { $0.id == "me/mage-flow-plain" }?.variant, .mageFlowTurbo)
    }

    /// `/v1/models` cannot tell Qwen-Image-2.1 from its Turbo (the server reads the
    /// pack's `sample_sigmas`), so the dir name picks the family, as for Mage-Flow Edit.
    func testQwenImageTurboIsKeyedOnTheDirName() {
        let models = [
            info("Qwen-Image-2.1-Turbo", arch: "qwen_image21", caps: ["image"]),
            info("Qwen-Image-2.1", arch: "qwen_image21", caps: ["image"]),
        ]
        let presets = CustomMediaModels.imagePresets(from: models)
        XCTAssertEqual(presets.first { $0.id == "Qwen-Image-2.1-Turbo" }?.variant, .qwenImage21Turbo)
        XCTAssertEqual(presets.first { $0.id == "Qwen-Image-2.1" }?.variant, .qwenImage21)
    }

    // MARK: - What gets a row

    /// Catalog repos never duplicate into custom rows (they're already preset
    /// rows), LAN entries never show under "On This Mac" (they have their own
    /// section), and the synthesized preset carries the family's knobs with
    /// its own id — which is also the repo, since a discovered id IS the
    /// on-disk `<org>/<name>` dir every resolver reads.
    func testCustomRowsAreLocalNonCatalogEntriesWithFamilyKnobs() {
        let models = [
            info(ImageModelPreset.krea2Turbo.repo, arch: "krea2_turbo", caps: ["image"]),
            info("me/krea-remix", arch: "krea2_turbo", caps: ["image"]),
            info("peer-flux@studio", arch: "flux2-klein-4b", caps: ["image"], lan: "studio"),
        ]
        let presets = CustomMediaModels.imagePresets(from: models)
        XCTAssertEqual(presets.map(\.id), ["me/krea-remix"])

        let custom = presets[0]
        XCTAssertEqual(custom.repo, "me/krea-remix")
        XCTAssertEqual(custom.name, "me/krea-remix")
        XCTAssertEqual(custom.resolutions, ImageModelPreset.krea2Turbo.resolutions)
        XCTAssertEqual(custom.settings(.good).steps, ImageModelPreset.krea2Turbo.settings(.good).steps)
        XCTAssertEqual(custom.approxRAMGB, ImageModelPreset.krea2Turbo.approxRAMGB)
    }

    /// A `krea2_raw` pack is Krea 2's undistilled base, not Turbo: it rides its own family, which offers real CFG
    /// at the server's 4.5 and Krea's 52 steps, while every other `krea*` pack stays Turbo.
    func testAKreaRawPackRidesTheRawFamilyWithGuidanceAndItsOwnSteps() {
        let models = [
            info("local/krea-2-raw", arch: "krea2_raw", caps: ["image"]),
            info("me/krea-remix", arch: "krea2_turbo", caps: ["image"]),
        ]
        let presets = CustomMediaModels.imagePresets(from: models)
        let raw = presets.first { $0.id == "local/krea-2-raw" }
        let turbo = presets.first { $0.id == "me/krea-remix" }
        XCTAssertEqual(raw?.variant, .krea2Raw)
        XCTAssertEqual(turbo?.variant, .krea2Turbo)
        XCTAssertEqual(raw?.supportsGuidance, true)
        XCTAssertEqual(raw?.defaultGuidance, 4.5)
        XCTAssertEqual(raw?.settings(.good).steps, 52)
        XCTAssertEqual(raw?.condWeightCount, 12)
        XCTAssertEqual(raw?.resolutions, ImageModelPreset.krea2Turbo.resolutions)
        XCTAssertEqual(raw?.supportsReferenceEdit, false)
        XCTAssertEqual(turbo?.supportsGuidance, false)
        // The Steps control reaches every one of Raw's tiers; the server takes up to 100.
        for q in QualityPreset.allCases { XCTAssertLessThanOrEqual(raw?.settings(q).steps ?? .max, raw?.maxSteps ?? 0) }
        XCTAssertEqual(raw?.maxSteps, 100)
        XCTAssertEqual(turbo?.maxSteps, 50)
    }

    /// End to end from the wire: a real `/v1/models` entry (verbatim server
    /// JSON shape, live 2026-08-09) parses into the ModelInfo the pickers
    /// read and produces its "On This Mac" row.
    func testServerListEntryParsesIntoAVideoRow() {
        let entry: [String: Any] = [
            "id": "antocorr/MiniMax-H3-FL2VA-MLX-Serve-2bit-text-encoder",
            "loaded": false, "state": "unloaded", "bytes_resident": 0,
            "capabilities": ["video"], "input_modalities": ["text"],
            "meta": ["architecture": "minimax_h3", "engine": "mlx",
                     "quantization": "4-bit", "context_length": 0],
        ]
        let m = APIClient.parseModelInfo(entry)
        XCTAssertEqual(m.architecture, "minimax_h3")
        XCTAssertNil(m.lanPeer)
        XCTAssertEqual(CustomMediaModels.videoPresets(from: [m]).map(\.id),
                       ["antocorr/MiniMax-H3-FL2VA-MLX-Serve-2bit-text-encoder"])
    }

    // MARK: - Settings resolution

    /// A persisted custom pick resolves against the live model list; with the
    /// list unavailable (server down) it falls back to the catalog default
    /// exactly like an unknown preset id always has.
    func testResolvedModelFindsCustomsAndFallsBackWhenAbsent() {
        var s = ImageGenSettings()
        s.modelId = "me/krea-remix"
        let models = [info("me/krea-remix", arch: "krea2_turbo", caps: ["image"])]
        XCTAssertEqual(s.resolvedModel(models: models).id, "me/krea-remix")
        XCTAssertEqual(s.resolvedModel(models: models).variant, .krea2Turbo)
        XCTAssertEqual(s.resolvedModel(models: []).id, ImageModelPreset.flux2Klein4B_Q4.id)
        // The parameterless var stays the catalog-only resolution.
        XCTAssertEqual(s.resolvedModel.id, ImageModelPreset.flux2Klein4B_Q4.id)
    }

    /// A LAN pick of a peer's CUSTOM model adopts the family preset by its
    /// base id — the pane gates canvases, frame ladders and request fields on
    /// the resolved preset, and keeping the previous pick's knobs is the
    /// H3-sent-LTX-shapes class (off-canvas sizes, frames below the trained
    /// floor).
    func testLanCustomVideoPickAdoptsItsFamilyPreset() {
        var s = VideoGenSettings()
        s.modelId = "lan:me/h3-requant@studio"
        let models = [info("me/h3-requant@studio", arch: "minimax_h3",
                           caps: ["video"], lan: "studio")]
        let resolved = s.resolvedModel(models: models)
        XCTAssertEqual(resolved.backend, .minimaxH3)
        XCTAssertEqual(resolved.frameOptions, VideoModelPreset.minimaxH3.frameOptions)
        // Unknown remote id with no matching entry: unchanged old behavior.
        XCTAssertEqual(s.resolvedModel(models: []).id, VideoModelPreset.ltx23Q4.id)
    }

    func testUnknownSpeechBackendNeverReceivesReferenceAudio() throws {
        let row = info("ext/custom", arch: "plugin_tts", caps: ["audio", "voice_cloning", "cloning"], modality: "speech")
        let model = try XCTUnwrap(CustomMediaModels.audioPresets(from: [row]).first)
        XCTAssertFalse(VoiceGenInputs.showsReference(model))
        XCTAssertNil(AudioGenRequest.clonableReference(.init(model: model, text: "hi", refAudioPath: "/tmp/old.wav")))
        XCTAssertNil(VoiceCloneMenuModel.resolvedCloneModel(configured: model, customs: [model],
                                                           isDownloaded: { $0.id == model.id }))
    }

    func testAnyServedSpeechModalityModelJoinsTheVoiceList() {
        let models = [
            info("ext/pocket-tts", arch: "pocket_tts", caps: ["audio"], modality: "speech", bytesOnDisk: 1_200_000_000),
            info("local/Supertonic-3-8bit", arch: "supertonic", caps: ["audio"], modality: "speech"),
            info("ext/kokoro-plugin", arch: "kokoro", caps: ["audio"], modality: "speech"),
            info("ext/music-plugin", arch: "my_music", caps: ["audio", "music"], modality: "music"),
            info("ext/sound-plugin", arch: "my_sound", caps: ["audio", "sound"], modality: "sound"),
            info("ext/lfm3-chat", arch: "lfm3_audio", caps: ["chat", "audio", "speech"]),
        ]
        let audio = CustomMediaModels.audioPresets(from: models)
        XCTAssertEqual(audio.map(\.id),
                       ["ext/kokoro-plugin", "ext/pocket-tts", "local/Supertonic-3-8bit"])

        let kokoro = audio.first { $0.id == "ext/kokoro-plugin" }!
        XCTAssertFalse(kokoro.supportsCloning)
        XCTAssertEqual(kokoro.backend, .kokoro)

        let supertonic = audio.first { $0.id == "local/Supertonic-3-8bit" }!
        XCTAssertFalse(supertonic.supportsCloning)
        XCTAssertEqual(supertonic.backend, .supertonic)

        // Unknown speech backend defaults to no cloning.
        let ext = audio.first { $0.id == "ext/pocket-tts" }!
        XCTAssertFalse(ext.supportsCloning)
        XCTAssertEqual(ext.backend, .customSpeech)
        XCTAssertEqual(ext.bundle.components[0].readyMarkers, ["config.json"])
        XCTAssertEqual(ext.approxDownloadGB, 1.2, accuracy: 0.01)
    }

    func testLanAndSavedCustomSpeechModelsResolveThroughAudioGenSettings() {
        let models = [
            info("ext/chatterbox@studio", arch: "chatterbox", caps: ["audio"],
                 lan: "studio", modality: "speech"),
        ]
        var lanSettings = AudioGenSettings()
        lanSettings.modelId = "lan:ext/chatterbox@studio"
        let resolvedLan = lanSettings.resolvedModel(models: models)
        XCTAssertEqual(resolvedLan.id, "ext/chatterbox")
        XCTAssertFalse(resolvedLan.supportsCloning)
        XCTAssertEqual(resolvedLan.backend, .customSpeech)

        var localSettings = AudioGenSettings()
        localSettings.modelId = "ext/local-tts"
        let localModels = [info("ext/local-tts", arch: "my_tts", caps: ["audio"], modality: "speech")]
        XCTAssertEqual(localSettings.resolvedModel(models: localModels).id, "ext/local-tts")
        XCTAssertFalse(localSettings.resolvedModel(models: localModels).supportsCloning)
        XCTAssertEqual(localSettings.resolvedModel(models: []).id, AudioModelPreset.qwen3TTS06B8bit.id)
    }
}

extension CustomMediaModelsTests {
    func testVoiceChoicesUseLocalSpeechModelsAndTypedSpeakers() throws {
        var omni = info("omni", arch: "lfm3_omni", caps: [], modality: "chat")
        omni.speaks = true
        let rows = [omni, info("mine", arch: "qwen3_tts", caps: [], modality: "speech"),
                    info("plain", arch: "external", caps: [], modality: "speech"),
                    info("peer", arch: "qwen3_tts", caps: [], lan: "Mac", modality: "speech"),
                    info("music", arch: "acestep", caps: [], modality: "music")]
        XCTAssertEqual(VoiceCloneMenuModel.speechModels(rows).map(\.name), ["mine", "omni", "plain"])
        let data = Data(#"{"tts_model_type":"custom_voice","talker_config":{"spk_id":{"ryan":3061,"aiden":2861}}}"#.utf8)
        let pack = try JSONDecoder().decode(VoicePack.self, from: data)
        XCTAssertEqual(pack.speakers, ["aiden", "ryan"])
        XCTAssertFalse(pack.canClone)
        let base = try JSONDecoder().decode(VoicePack.self, from: Data(#"{"tts_model_type":"base"}"#.utf8))
        XCTAssertTrue(base.canClone)
        XCTAssertTrue(base.speakers.isEmpty)
    }
}
