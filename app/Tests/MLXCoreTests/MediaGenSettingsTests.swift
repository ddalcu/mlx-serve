import XCTest
@testable import MLXCore

/// Sticky generation settings: each of the three media panels persists its
/// last-used controls to UserDefaults (Codable JSON, migration-safe decode) and
/// reconstructs the non-Codable presets / resolutions by stable `id`. Mirrors
/// the `ServerOptions` / `MediaBundle` persistence contract.
final class MediaGenSettingsTests: XCTestCase {

    // MARK: - Round-trip encode/decode equality

    func testImageSettingsRoundTrips() throws {
        var s = ImageGenSettings()
        s.modelId = "mflux/flux2-klein-4b-q4"
        s.quality = .superQuality
        s.resolutionId = "1216x832"
        s.steps = 33
        s.seed = 7
        s.keepResident = true
        s.prompt = "a copper moka pot"
        s.negativePrompt = "blurry"
        s.promptHeight = 240
        s.showAdvanced = true
        s.livePreview = true
        s.sourcePath = "/tmp/source.png"
        s.refPaths = ["/tmp/ref1.png", "/tmp/ref2.png"]
        let decoded = try JSONDecoder().decode(ImageGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)
    }

    /// A blob from before the draft was persisted decodes to the defaults for
    /// the new keys: empty prompts, no source, Advanced closed.
    func testImageBlobWithoutTheDraftKeysStillDecodes() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(ImageGenSettings())) as! [String: Any]
        for key in ["prompt", "negativePrompt", "promptHeight", "showAdvanced", "sourcePath", "refPaths"] {
            obj.removeValue(forKey: key)
        }
        let decoded = try JSONDecoder().decode(
            ImageGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded, ImageGenSettings())
    }

    func testImageSettingsClampAStalePromptHeightOnDecode() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(ImageGenSettings())) as! [String: Any]
        obj["promptHeight"] = 9999.0
        let decoded = try JSONDecoder().decode(
            ImageGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.promptHeight, PromptEditorHeight.maxHeight)
    }

    /// Settings saved by an older build still carry `guidance` and `safeMode`,
    /// both retired. The tolerant decoder must ignore the leftovers rather than
    /// throwing, or every existing user's image settings reset on upgrade.
    /// `negativePrompt` is read again since the draft is persisted, so an old
    /// value comes back as what it was: the user's own text.
    func testImageSettingsIgnoresRetiredKeysFromOlderBuilds() throws {
        let legacy = Data("""
        {"modelId":"mflux/flux2-klein-4b-q4","quality":"Quality","resolutionId":"1216x832",
         "steps":33,"guidance":4.5,"seed":7,"negativePrompt":"blurry","safeMode":false,
         "keepResident":true,"strength":0.4,"editMode":false}
        """.utf8)
        let s = try JSONDecoder().decode(ImageGenSettings.self, from: legacy)
        XCTAssertEqual(s.steps, 33)
        XCTAssertEqual(s.seed, 7)
        XCTAssertEqual(s.resolutionId, "1216x832")
        XCTAssertTrue(s.keepResident)
        XCTAssertEqual(s.strength, 0.4)
        XCTAssertFalse(s.editMode)
        XCTAssertEqual(s.negativePrompt, "blurry")
    }

    func testAudioSettingsRoundTrips() throws {
        var s = AudioGenSettings()
        s.modelId = "mlx-audio/qwen3-tts-1.7b-base"
        s.keepResident = true
        s.text = "round-trip me"
        let decoded = try JSONDecoder().decode(AudioGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)
    }

    func testVideoSettingsRoundTrips() throws {
        var s = VideoGenSettings()
        s.quality = .quality
        s.resolutionId = "768x512"
        s.numFrames = 49
        s.fps = 24
        s.mode = .twoStage
        s.steps = 30
        s.cfgScale = 3.0
        s.stgScale = 1.0
        s.seed = 99
        s.keepResident = true
        // REGRESSION: the tolerant decoder listed every field EXCEPT
        // bestQuality, so H3's "Max quality" toggle silently reset to off on
        // every app relaunch (saved, then dropped on load).
        s.bestQuality = true
        let decoded = try JSONDecoder().decode(VideoGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)
    }

    /// EVERY field off its default, because the decoder lists keys by hand and
    /// a key it forgets comes back as the default on every launch — four knobs
    /// (refine steps, audio guidance, chained windows, the DiffVAE toggle)
    /// did exactly that, and a round trip on defaults could not see it.
    func testVideoEveryFieldRoundTrips() throws {
        var s = VideoGenSettings()
        s.modelId = VideoModelPreset.minimaxH3.id
        s.quality = .fast
        s.resolutionId = ResolutionOption.custom.id
        s.numFrames = 141
        s.fps = 30
        s.mode = .twoStageHQ
        s.steps = 21
        s.cfgScale = 2.5
        s.stgScale = 1.5
        s.seed = 7
        s.keepResident = true
        s.bestQuality = true
        s.diffusionDecoder = true
        s.turbo = true
        s.stage2Steps = 4
        s.cfgAudioScale = 5.5
        s.chainWindows = 3
        s.loras = [LoraAdapter(path: "/tmp/style.safetensors", scale: 0.8)]
        s.livePreview = true
        s.promptHeight = 200
        s.customWidth = 960
        s.customHeight = 544
        s.prompt = "a cat on <Picture 1>"
        s.firstFramePath = "/tmp/first.png"
        s.lastFramePath = "/tmp/last.png"
        s.audioSource = .speech
        s.audioPath = "/tmp/line.wav"
        s.speechText = "Good morning."
        s.refImagePaths = ["/tmp/a.png", "/tmp/b.png"]
        s.refVideoPaths = ["/tmp/c.mov"]
        s.refAudioPaths = ["/tmp/d.wav"]
        s.refImageSize = .max
        s.showMediaInputs = false
        s.showAdvanced = true
        s.storyboardMode = true
        s.storyboard = [StoryboardSegment(prompt: "a fox", seconds: 9, endFramePath: "/tmp/fox.png")]
        var decoded = try JSONDecoder().decode(VideoGenSettings.self, from: try JSONEncoder().encode(s))
        // A row's id is not persisted (by design), so the stack is compared by
        // what it carries and then set aside for the whole-blob comparison.
        XCTAssertEqual(decoded.loras.map(\.path), s.loras.map(\.path))
        XCTAssertEqual(decoded.loras.map(\.scale), s.loras.map(\.scale))
        decoded.loras = s.loras
        XCTAssertEqual(decoded, s)
    }

    /// Slider LoRAs run -1...1 and some -20...20: the slider starts at ±2 and
    /// only widens when a value outside it is entered, never narrows.
    func testLoraScaleSliderBoundWidensToFitTheValue() {
        XCTAssertEqual(LoraScale.sliderBound(for: 0), 2)
        XCTAssertEqual(LoraScale.sliderBound(for: 1.3), 2)
        XCTAssertEqual(LoraScale.sliderBound(for: -2), 2)
        XCTAssertEqual(LoraScale.sliderBound(for: -15), 20)
        XCTAssertEqual(LoraScale.sliderBound(for: 20), 20)
        XCTAssertEqual(LoraScale.sliderBound(for: 20.5), 30)
        XCTAssertEqual(LoraScale.sliderBound(for: LoraScale.limit), LoraScale.limit)
        XCTAssertEqual(LoraScale.sliderStep(bound: 2), 0.05)
        XCTAssertEqual(LoraScale.sliderStep(bound: 20), 0.5)
    }

    func testLoraScaleFloorFollowsTheNegativeToggleAndTamesOverflow() {
        XCTAssertEqual(LoraScale.clamped(-20, allowsNegative: true), -20)
        XCTAssertEqual(LoraScale.clamped(-0.35, allowsNegative: true), -0.35)
        XCTAssertEqual(LoraScale.clamped(-0.35, allowsNegative: false), 0)
        XCTAssertEqual(LoraScale.clamped(20, allowsNegative: false), 20)
        XCTAssertEqual(LoraScale.clamped(1e30, allowsNegative: false), LoraScale.limit)
        XCTAssertEqual(LoraScale.clamped(-.infinity, allowsNegative: true), -LoraScale.limit)
        XCTAssertEqual(LoraScale.clamped(.nan, allowsNegative: true), 0)
    }

    /// Blobs saved before the toggle existed: a negative scale keeps working, the rest stay unsigned.
    func testLoraAdapterWithoutTheToggleKeyDecodesFromItsScale() throws {
        let old = Data(#"[{"path":"/a.safetensors","scale":-0.75},{"path":"/b.safetensors","scale":0.8}]"#.utf8)
        let decoded = try JSONDecoder().decode([LoraAdapter].self, from: old)
        XCTAssertEqual(decoded.map(\.allowsNegative), [true, false])
        XCTAssertEqual(decoded.map(\.scale), [-0.75, 0.8])
        let again = try JSONDecoder().decode([LoraAdapter].self, from: JSONEncoder().encode(decoded))
        XCTAssertEqual(again.map(\.allowsNegative), [true, false])
    }

    /// A blob from before the draft was persisted decodes to the defaults for
    /// the new keys — an empty draft, the media block open, Advanced closed.
    func testVideoBlobWithoutTheDraftKeysStillDecodes() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(VideoGenSettings())) as! [String: Any]
        for key in ["prompt", "firstFramePath", "lastFramePath", "audioSource", "audioPath",
                    "speechText", "refImagePaths", "refVideoPaths", "refAudioPaths",
                    "refImageSize", "showMediaInputs", "showAdvanced", "storyboardMode", "storyboard"] {
            obj.removeValue(forKey: key)
        }
        let decoded = try JSONDecoder().decode(
            VideoGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded, VideoGenSettings())
    }

    /// A persisted LAN pick ("lan:<model>@<peer>") whose base id matches a
    /// local preset resolves to THAT preset, not the LTX fallback — the pane
    /// gates ladders, resolutions and request fields on `resolvedModel`, so
    /// falling back to LTX sent a remote H3 off-canvas sizes and frame counts
    /// below its trained floor (the cross-pollution class).
    func testVideoResolvesLanModelToItsMatchingPreset() {
        var s = VideoGenSettings()
        s.modelId = "lan:" + VideoModelPreset.minimaxH3.id + "@studio"
        XCTAssertEqual(s.resolvedModel.id, VideoModelPreset.minimaxH3.id)
        // An unknown remote model keeps today's LTX fallback.
        s.modelId = "lan:someone/custom-video@studio"
        XCTAssertEqual(s.resolvedModel.id, VideoModelPreset.ltx23Q4.id)
    }

    // MARK: - Reconstruct preset / resolution by id

    func testImageResolvesModelById() {
        var s = ImageGenSettings()
        s.modelId = "krea/krea-2-turbo-mlx-serve"
        XCTAssertEqual(s.resolvedModel.id, "krea/krea-2-turbo-mlx-serve")
    }

    func testImageResolvesResolutionById() {
        var s = ImageGenSettings()
        s.resolutionId = "1216x832"
        let m = ImageModelPreset.flux2Klein4B_Q4
        XCTAssertEqual(s.resolvedResolution(for: m).id, "1216x832")
        XCTAssertEqual(s.resolvedResolution(for: m).width, 1216)
        XCTAssertEqual(s.resolvedResolution(for: m).height, 832)
    }

    func testAudioResolvesModelById() {
        var s = AudioGenSettings()
        s.modelId = "mlx-audio/qwen3-tts-1.7b-base"
        XCTAssertEqual(s.resolvedModel.id, "mlx-audio/qwen3-tts-1.7b-base")
    }

    func testVideoResolvesModelAndResolutionById() {
        var s = VideoGenSettings()
        s.modelId = VideoModelPreset.ltx23Q4.id
        s.resolutionId = "768x512"
        XCTAssertEqual(s.resolvedModel.id, VideoModelPreset.ltx23Q4.id)
        XCTAssertEqual(s.resolvedResolution(for: s.resolvedModel).id, "768x512")
    }

    // MARK: - Unknown id falls back to the preset default

    func testImageUnknownModelFallsBackToDefault() {
        var s = ImageGenSettings()
        s.modelId = "does/not-exist"
        XCTAssertEqual(s.resolvedModel.id, ImageModelPreset.flux2Klein4B_Q4.id)
    }

    func testImageUnknownResolutionFallsBackToModelDefault() {
        var s = ImageGenSettings()
        s.resolutionId = "9999x9999"
        let m = ImageModelPreset.flux2Klein4B_Q4
        XCTAssertEqual(s.resolvedResolution(for: m).id, m.defaultResolution.id)
    }

    func testAudioUnknownModelFallsBackToDefault() {
        var s = AudioGenSettings()
        s.modelId = "nope/nope"
        XCTAssertEqual(s.resolvedModel.id, AudioModelPreset.qwen3TTS06B8bit.id)
    }

    @MainActor
    func testAnUntouchedVoiceModelOpensOnOneThatIsDownloaded() {
        let onlyKokoro: (AudioModelPreset) -> Bool = { $0 == .kokoro82M }
        var s = AudioGenSettings()
        XCTAssertEqual(s.resolvedModel(models: [], isDownloaded: onlyKokoro), .kokoro82M)
        XCTAssertEqual(s.resolvedModel(models: [], isDownloaded: { _ in false }), .qwen3TTS06B8bit)
        s.modelId = AudioModelPreset.qwen3TTS06B8bit.id
        XCTAssertEqual(s.resolvedModel(models: [], isDownloaded: onlyKokoro), .qwen3TTS06B8bit,
                       "a pick wins even when it is not downloaded")
    }

    @MainActor
    func testAPackThatTakesNoReferenceClipIsNeverPickedForYou() throws {
        let root = NSTemporaryDirectory() + "voice-auto-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: root) }
        let id = "local/some-qwen3-tts"
        let dir = root + "/" + id
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let models = [ModelInfo(name: id, quantBits: 8, layers: 0, hiddenSize: 0, vocabSize: 0, contextLength: 0,
                                modelMaxTokens: 0, architecture: "qwen3_tts", capabilities: ["audio"],
                                modality: "speech")]
        func opensOn(_ s: AudioGenSettings, packType: String) throws -> String {
            try Data(#"{"model_type":"qwen3_tts","tts_model_type":"\#(packType)"}"#.utf8)
                .write(to: URL(fileURLWithPath: dir + "/config.json"))
            try Data(count: 8).write(to: URL(fileURLWithPath: dir + "/model.safetensors"))
            return s.resolvedModel(models: models, roots: [root]) { $0.id == id }.id
        }
        var s = AudioGenSettings()
        XCTAssertEqual(try opensOn(s, packType: "base"), id)
        XCTAssertEqual(try opensOn(s, packType: "custom_voice"), AudioModelPreset.qwen3TTS06B8bit.id)
        XCTAssertEqual(try opensOn(s, packType: "voice_design"), AudioModelPreset.qwen3TTS06B8bit.id)
        s.modelId = id
        XCTAssertEqual(try opensOn(s, packType: "custom_voice"), id, "a pick by hand stays")

        let defaultDir = root + "/" + AudioModelPreset.qwen3TTS06B8bit.repo
        try FileManager.default.createDirectory(atPath: defaultDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}"#.utf8)
            .write(to: URL(fileURLWithPath: defaultDir + "/config.json"))
        let untouched = AudioGenSettings()
        XCTAssertEqual(untouched.resolvedModel(models: [], roots: [root],
                                               isDownloaded: { $0 == .qwen3TTS06B8bit }),
                       .kokoro82M, "a downloaded default pack that cannot clone is not picked")
    }

    func testVideoUnknownModelAndResolutionFallBack() {
        var s = VideoGenSettings()
        s.modelId = "nope/nope"
        s.resolutionId = "1x1"
        XCTAssertEqual(s.resolvedModel.id, VideoModelPreset.ltx23Q4.id)
        let m = s.resolvedModel
        // With nothing saved the canvas is sized for THIS Mac, not a static
        // default — but it is always a rung the picker offers.
        let r = s.resolvedResolution(for: m)
        XCTAssertEqual(r.id, m.recommendedResolution(totalGB: RAMChecker.totalGB).id)
        XCTAssertTrue(m.resolutions.contains(r))
    }

    // MARK: - Migration-safe decode: a missing key defaults, never throws

    func testImageMigrationSafeDecodeDropsKey() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(ImageGenSettings())) as! [String: Any]
        obj.removeValue(forKey: "steps")
        let decoded = try JSONDecoder().decode(
            ImageGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.steps, ImageGenSettings().steps)
    }

    func testAudioMigrationSafeDecodeDropsKey() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(AudioGenSettings())) as! [String: Any]
        obj.removeValue(forKey: "text")
        let decoded = try JSONDecoder().decode(
            AudioGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.text, AudioGenSettings().text)
    }

    /// Saved blobs from before the dead knobs went still carry `speed`,
    /// `temperature` and `refText`. They must decode and keep everything
    /// else, or the update silently resets everyone's voice draft.
    func testAudioSettingsFromBeforeTheDeadKnobsWentStillDecode() throws {
        let legacy = Data(#"""
        {"modelId":"mlx-audio/qwen3-tts-1.7b-base","speed":1.4,"temperature":0.9,
         "keepResident":true,"text":"keep me","refAudioPath":"/tmp/v.wav","refText":"hello"}
        """#.utf8)
        let decoded = try JSONDecoder().decode(AudioGenSettings.self, from: legacy)
        XCTAssertEqual(decoded.modelId, "mlx-audio/qwen3-tts-1.7b-base")
        XCTAssertTrue(decoded.keepResident)
        XCTAssertEqual(decoded.text, "keep me")
        XCTAssertEqual(decoded.refAudioPath, "/tmp/v.wav")
    }

    func testVideoMigrationSafeDecodeDropsKey() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(VideoGenSettings())) as! [String: Any]
        obj.removeValue(forKey: "mode")
        obj.removeValue(forKey: "numFrames")
        let decoded = try JSONDecoder().decode(
            VideoGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.mode, VideoGenSettings().mode)
        XCTAssertEqual(decoded.numFrames, VideoGenSettings().numFrames)
    }

    // MARK: - 3D settings (Hunyuan3D pane)

    func testModel3DSettingsRoundTrips() throws {
        var s = Model3DGenSettings()
        s.steps = 45
        s.guidance = 6.5
        s.resolution = 128
        s.keepResident = true
        s.turntable = false
        s.texture = true
        s.photoPath = "/tmp/object.png"
        s.showAdvanced = true
        let decoded = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)
    }

    /// A blob from before the draft was persisted decodes to the defaults for
    /// the new keys: no photo, Advanced closed.
    func testModel3DBlobWithoutTheDraftKeysStillDecodes() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(Model3DGenSettings())) as! [String: Any]
        for key in ["photoPath", "showAdvanced"] { obj.removeValue(forKey: key) }
        let decoded = try JSONDecoder().decode(
            Model3DGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded, Model3DGenSettings())
    }

    func testModel3DLegacy380ResolutionMigratesTo384() throws {
        // Pre-FlashVDM builds persisted a "380 (fine)" picker option; the pane
        // now offers the reference-default 384 — decode migrates 380 so the
        // segmented picker never comes up with no selected option.
        var s = Model3DGenSettings()
        s.resolution = 380
        let decoded = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded.resolution, 384)
    }

    func testModel3DTrellis2SettingsRoundTripAndOldBlobsKeepTheDefaults() throws {
        var s = Model3DGenSettings()
        s.trellisResolution = 1536
        s.decimationTarget = 600_000
        s.textureSize = 4096
        s.finish = .glossy
        let decoded = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)

        var obj = try JSONSerialization.jsonObject(with: try JSONEncoder().encode(Model3DGenSettings())) as! [String: Any]
        for key in ["trellisResolution", "decimationTarget", "textureSize", "finish"] { obj.removeValue(forKey: key) }
        let old = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(old.trellisResolution, 1024)
        XCTAssertEqual(old.decimationTarget, 300_000)
        XCTAssertEqual(old.textureSize, 2048)
        XCTAssertEqual(old.finish, .model)
    }

    func testModel3DIdolSettingsRoundTripSnapTheCountAndOldBlobsKeepTheDefaults() throws {
        var s = Model3DGenSettings()
        s.splatSteps = 30
        s.splatGuidance = 2.0
        s.splatGaussians = 524_288
        s.splatPhoto = .photo
        let decoded = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONEncoder().encode(s))
        XCTAssertEqual(decoded, s)

        var obj = try JSONSerialization.jsonObject(with: try JSONEncoder().encode(s)) as! [String: Any]
        obj["splatGaussians"] = 300_000
        let snapped = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(snapped.splatGaussians, 262_144, "a stored count that is none of the pane's options snaps to the nearest")

        for key in ["splatSteps", "splatGuidance", "splatGaussians", "splatPhoto"] { obj.removeValue(forKey: key) }
        let old = try JSONDecoder().decode(Model3DGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(old.splatSteps, 50)
        XCTAssertEqual(old.splatGuidance, 3.0)
        XCTAssertEqual(old.splatGaussians, 262_144)
        XCTAssertEqual(old.splatPhoto, .render)
    }

    func testModel3DResolvesModelByIdAndFallsBack() {
        var s = Model3DGenSettings()
        s.modelId = Model3DModelPreset.hunyuan3d21_8bit.id
        XCTAssertEqual(s.resolvedModel.id, Model3DModelPreset.hunyuan3d21_8bit.id)
        s.modelId = "nope/nope"
        XCTAssertEqual(s.resolvedModel.id, Model3DModelPreset.idol_8bit.id)
    }

    /// Idol is the recommended 3D model: a pane nobody has used starts on it and leads its picker. A pick already
    /// saved (the test above) is the user's and is kept.
    func testModel3DStartsOnIdol() {
        XCTAssertEqual(Model3DGenSettings().resolvedModel, .idol_8bit)
        XCTAssertEqual(Model3DModelPreset.all.first, .idol_8bit)
    }

    func testModel3DDefaultsMatchThePreset() {
        // The pane's defaults must line up with the request contract: 30 steps,
        // guidance 5.0, octree 384 (reference default — affordable since the
        // FlashVDM hierarchical volume decode), turntable on, keep-loaded off.
        let s = Model3DGenSettings()
        XCTAssertEqual(s.steps, 30)
        XCTAssertEqual(s.guidance, 5.0)
        XCTAssertEqual(s.resolution, 384)
        XCTAssertTrue(s.turntable)
        XCTAssertFalse(s.keepResident)
    }

    func testModel3DMigrationSafeDecodeDropsKey() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(Model3DGenSettings())) as! [String: Any]
        obj.removeValue(forKey: "resolution")
        obj.removeValue(forKey: "turntable")
        let decoded = try JSONDecoder().decode(
            Model3DGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.resolution, Model3DGenSettings().resolution)
        XCTAssertEqual(decoded.turntable, Model3DGenSettings().turntable)
    }

    // MARK: - Resizable prompt editor

    /// A dragged height is persisted, so a value from a different window size —
    /// or a garbage one — must never leave the editor unusable or off-screen.
    func testPromptEditorHeightIsClampedBothWays() {
        XCTAssertEqual(PromptEditorHeight.clamp(4000), PromptEditorHeight.maxHeight)
        XCTAssertEqual(PromptEditorHeight.clamp(0), PromptEditorHeight.minHeight)
        XCTAssertEqual(PromptEditorHeight.clamp(-50), PromptEditorHeight.minHeight)
        XCTAssertEqual(PromptEditorHeight.clamp(.nan), PromptEditorHeight.defaultHeight)
        XCTAssertEqual(PromptEditorHeight.clamp(240), 240)
    }

    func testVideoSettingsClampAStalePromptHeightOnDecode() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(VideoGenSettings())) as! [String: Any]
        obj["promptHeight"] = 9999.0
        let decoded = try JSONDecoder().decode(
            VideoGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.promptHeight, PromptEditorHeight.maxHeight)
        // Absent key = an older build's blob → the default, not zero.
        obj.removeValue(forKey: "promptHeight")
        let old = try JSONDecoder().decode(
            VideoGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(old.promptHeight, PromptEditorHeight.defaultHeight)
    }

    func testMusicSettingsClampAStaleLyricsHeightOnDecode() throws {
        var obj = try JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(MusicGenSettings())) as! [String: Any]
        obj["lyricsHeight"] = 9999.0
        let decoded = try JSONDecoder().decode(
            MusicGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(decoded.lyricsHeight, PromptEditorHeight.maxHeight)
        // Absent key = an older build's blob → the default, not zero.
        obj.removeValue(forKey: "lyricsHeight")
        let old = try JSONDecoder().decode(
            MusicGenSettings.self, from: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(old.lyricsHeight, PromptEditorHeight.defaultHeight)
    }
}
