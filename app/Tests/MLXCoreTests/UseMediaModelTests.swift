import SwiftUI
import XCTest
@testable import MLXCore

/// "Use" on a media model opens its pane with THAT model selected, not the one the pane saved last.
@MainActor
final class UseMediaModelTests: XCTestCase {
    private let keys = ["imageGenSettings", "videoGenSettings", "audioGenSettings",
                        "musicGenSettings", "soundGenSettings", "model3dGenSettings", "customModelPath"]
    private var saved: [String: Any] = [:]

    override func setUp() {
        super.setUp()
        _ = NSApplication.shared
        // SwiftUI builds its accessibility tree only when asked, and `shown` reads it.
        setAccessibility(true)
        saved = keys.reduce(into: [:]) { $0[$1] = UserDefaults.standard.object(forKey: $1) }
        keys.forEach { UserDefaults.standard.removeObject(forKey: $0) }
        // Enough for any pack, so Generate starts on a small Mac too.
        RAMChecker.totalGBOverride = 512
    }

    override func tearDown() {
        RAMChecker.totalGBOverride = nil
        setAccessibility(false)
        keys.forEach { UserDefaults.standard.set(saved[$0], forKey: $0) }
        super.tearDown()
    }

    private func setAccessibility(_ on: Bool) {
        NSApp.accessibilitySetValue(on, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
    }

    /// Mounts a pane and lets its hydrate and deferred work run.
    private func mount<V: View>(_ view: V, _ app: AppState, then act: (NSWindow) -> Void = { _ in }) {
        let host = NSHostingView(rootView: view
            .environmentObject(app).environmentObject(app.server).environmentObject(app.downloads))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 900, height: 700),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        settle()
        act(window)
        window.contentView = nil
        window.close()
    }

    private func settle() {
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
    }

    private func row(_ id: String, _ architecture: String) -> ModelInfo {
        ModelInfo(name: id, quantBits: 4, layers: 0, hiddenSize: 0,
                  vocabSize: 0, contextLength: 0, modelMaxTokens: 0, architecture: architecture)
    }

    /// A models root holding one checkpoint, scanned as the app scans its folders.
    private func onDisk(_ id: String, _ modelType: String, _ app: AppState) throws -> (LocalModel, root: String) {
        let root = NSTemporaryDirectory() + "use-media-" + UUID().uuidString
        addTeardownBlock { try? FileManager.default.removeItem(atPath: root) }
        let dir = root + "/" + id
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try #"{"model_type":"\#(modelType)"}"#.write(toFile: dir + "/config.json", atomically: true, encoding: .utf8)
        try Data(count: 2 << 20).write(to: URL(fileURLWithPath: dir + "/model.safetensors"))
        app.downloads.customRoot = root
        app.refreshModels()
        let folder = "/" + (root as NSString).lastPathComponent + "/" + id
        func scanned() -> LocalModel? { app.localModels.first { $0.path.hasSuffix(folder) } }
        let deadline = Date().addingTimeInterval(60)
        while scanned() == nil && Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.05)) }
        return (try XCTUnwrap(scanned()), root)
    }

    private func use(_ modality: MediaModality, _ id: String, _ modelType: String, _ app: AppState) throws -> String {
        let (model, root) = try onDisk(id, modelType, app)
        app.pickMediaModel(modality, id: model.name, path: model.path)
        return root
    }

    /// With the server stopped there is no row: the folder on disk says what the model is.
    func testCustomCheckpointIsSelectedWithTheServerStopped() throws {
        let app = AppState(startServerAtLaunch: false)

        let root = try use(.image, "me/my-krea", "krea2_turbo", app)
        mount(ImageGenView().environmentObject(app.imageGen), app)
        XCTAssertEqual(ImageGenSettings.load().modelId, "me/my-krea")
        XCTAssertEqual(ImageGenSettings.load().steps,
                       ImageModelPreset.krea2Turbo.settings(ImageModelPreset.krea2Turbo.defaultQuality).steps)
        // The server's id for that folder, and the folder generation loads.
        XCTAssertEqual(ImageGenSettings.load().resolvedModel(models: [row("me/my-krea", "krea2_turbo")]).id, "me/my-krea")
        XCTAssertNotNil(ServerManager.resolveModelDir(repo: "me/my-krea", modelsRoot: root))

        _ = try use(.video, "me/my-h3", "minimax_h3", app)
        mount(VideoGenView().environmentObject(app.videoGen), app)
        XCTAssertEqual(VideoGenSettings.load().modelId, "me/my-h3")

        _ = try use(.voice, "me/my-tts", "qwen3_tts", app)
        mount(VoiceGenView().environmentObject(app.audioGen), app)
        XCTAssertEqual(AudioGenSettings.load().modelId, "me/my-tts")

        _ = try use(.music, "me/my-yue", "yue2", app)
        mount(MusicGenView().environmentObject(app.musicGen), app)
        XCTAssertEqual(MusicGenSettings.load().modelId, "me/my-yue")

        _ = try use(.sound, "me/my-sfx", "stable_audio3", app)
        mount(SoundGenView().environmentObject(app.soundGen), app)
        XCTAssertEqual(SoundGenSettings.load().modelId, "me/my-sfx")

        _ = try use(.mesh, "me/my-mesh", "hunyuan3d", app)
        mount(Model3DGenView().environmentObject(app.model3dGen), app)
        XCTAssertEqual(Model3DGenSettings.load().modelId, "me/my-mesh")
    }

    /// Presets the pane does not list by name are still the family of the folder on disk.
    func testAnUnlistedCatalogPackIsSelectedWithTheServerStopped() throws {
        let preset = ImageModelPreset.krea2Raw
        let app = AppState(startServerAtLaunch: false)
        _ = try use(.image, preset.repo, "krea2_raw", app)
        mount(ImageGenView().environmentObject(app.imageGen), app)

        let s = ImageGenSettings.load()
        XCTAssertEqual(s.modelId, preset.repo)
        XCTAssertEqual(s.steps, preset.settings(preset.defaultQuality).steps)
    }

    /// Mage-Flow ships no config.json, so the folder scan does not list it: only the server can say what it is.
    func testAPackWithNoConfigIsSelectedOnceTheServerListsIt() throws {
        for preset in [ImageModelPreset.mageFlowTurbo, .mageFlowEditTurbo] {
            UserDefaults.standard.removeObject(forKey: "imageGenSettings")
            let app = AppState(startServerAtLaunch: false)
            let root = NSTemporaryDirectory() + "use-media-" + UUID().uuidString
            addTeardownBlock { try? FileManager.default.removeItem(atPath: root) }
            let dir = root + "/" + preset.repo
            try FileManager.default.createDirectory(atPath: dir + "/transformer", withIntermediateDirectories: true)
            try "{}".write(toFile: dir + "/model_index.json", atomically: true, encoding: .utf8)
            try Data(count: 2 << 20).write(to: URL(fileURLWithPath: dir + "/transformer/model.safetensors"))
            app.downloads.customRoot = root

            app.pickMediaModel(.image, id: preset.repo)
            mount(ImageGenView().environmentObject(app.imageGen), app) { _ in
                app.server.allModels = [row(preset.repo, "mage_flow")]
                settle()
            }
            XCTAssertEqual(ImageGenSettings.load().modelId, preset.repo)
            XCTAssertEqual(ImageGenSettings.load().steps, preset.settings(preset.defaultQuality).steps, preset.repo)
        }
    }

    /// Every string the window shows, as accessibility reads it.
    private func shown(_ element: Any) -> [String] {
        guard let node = element as? NSObject else { return [] }
        func read(_ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            return node.responds(to: selector) ? node.perform(selector)?.takeUnretainedValue() : nil
        }
        let own = ["accessibilityLabel", "accessibilityValue"].compactMap { read($0) as? String }
        return own + (read("accessibilityChildren") as? [Any] ?? []).flatMap { shown($0) }
    }

    /// The saved model is unknown when the page opens and known while it is still open.
    private func openThenArrive<V: View>(_ view: V, _ app: AppState, _ id: String, fallback: String,
                                         saved: () -> String, edit: (NSWindow) -> Void, arrive: () throws -> Void,
                                         file: StaticString = #filePath, line: UInt = #line) {
        mount(view, app) { window in
            XCTAssertTrue(shown(window).contains(fallback), "default not shown", file: file, line: line)
            XCTAssertFalse(shown(window).contains(id), "claims the saved model", file: file, line: line)
            edit(window)
            XCTAssertEqual(saved(), id, "the default was saved over the pick", file: file, line: line)
            do { try arrive() } catch { XCTFail("\(error)", file: file, line: line) }
            settle()
            XCTAssertTrue(shown(window).contains(id), "did not move to the saved model", file: file, line: line)
            XCTAssertEqual(saved(), id, file: file, line: line)
        }
        app.server.allModels = []
    }

    private func pickResolution(_ window: NSWindow) {
        guard let control = window.contentView.flatMap({ find(NSSegmentedControl.self, in: $0) }) else {
            return XCTFail("no segmented control")
        }
        control.selectedSegment = 1
        control.sendAction(control.action, to: control.target)
        settle()
    }

    func testAnUnknownSavedModelIsKeptAndSelectedWhenItArrives() throws {
        let app = AppState(startServerAtLaunch: false)

        var image = ImageGenSettings()
        image.modelId = "me/late-image"
        image.save()
        openThenArrive(ImageGenView().environmentObject(app.imageGen), app, "me/late-image",
                       fallback: ImageModelPreset.flux2Klein4B_Q4.name,
                       saved: { ImageGenSettings.load().modelId }, edit: typeIntoTheDraft,
                       // The first folder scan landing after the page opened.
                       arrive: { _ = try onDisk("me/late-image", "krea2_turbo", app) })

        var video = VideoGenSettings()
        video.modelId = "me/late-video"
        video.turbo = true
        video.steps = 4
        video.chainWindows = 2
        video.save()
        openThenArrive(VideoGenView().environmentObject(app.videoGen), app, "me/late-video",
                       fallback: VideoModelPreset.ltx23Q4.name,
                       saved: { VideoGenSettings.load().modelId }, edit: typeIntoTheDraft,
                       arrive: { app.server.allModels = [row("me/late-video", "minimax_h3")] })
        // Leaving before the model arrives keeps its values too.
        video.save()
        mount(VideoGenView().environmentObject(app.videoGen), app) { typeIntoTheDraft($0) }
        XCTAssertNotEqual(VideoGenSettings.load().prompt, video.prompt, "the draft was not saved")
        XCTAssertTrue(VideoGenSettings.load().turbo)
        XCTAssertEqual(VideoGenSettings.load().steps, 4)
        XCTAssertEqual(VideoGenSettings.load().chainWindows, 2)

        var voice = AudioGenSettings()
        voice.modelId = "me/late-voice"
        voice.save()
        openThenArrive(VoiceGenView().environmentObject(app.audioGen), app, "me/late-voice",
                       fallback: AudioModelPreset.qwen3TTS06B8bit.name,
                       saved: { AudioGenSettings.load().modelId }, edit: typeIntoTheDraft,
                       arrive: { app.server.allModels = [row("me/late-voice", "kokoro")] })

        var music = MusicGenSettings()
        music.modelId = "me/late-music"
        music.save()
        openThenArrive(MusicGenView().environmentObject(app.musicGen), app, "me/late-music",
                       fallback: MusicModelPreset.acestepXLTurbo8bit.name,
                       saved: { MusicGenSettings.load().modelId }, edit: typeIntoTheDraft,
                       arrive: { app.server.allModels = [row("me/late-music", "yue2")] })

        var sound = SoundGenSettings()
        sound.modelId = "me/late-sound"
        sound.save()
        openThenArrive(SoundGenView().environmentObject(app.soundGen), app, "me/late-sound",
                       fallback: SoundModelPreset.stableAudio3SmallSFX.name,
                       saved: { SoundGenSettings.load().modelId }, edit: typeIntoTheDraft,
                       arrive: { app.server.allModels = [row("me/late-sound", "stable_audio3")] })

        var mesh = Model3DGenSettings()
        mesh.modelId = "me/late-mesh"
        mesh.showAdvanced = true
        mesh.save()
        openThenArrive(Model3DGenView().environmentObject(app.model3dGen), app, "me/late-mesh",
                       fallback: Model3DModelPreset.recommended.name,
                       saved: { Model3DGenSettings.load().modelId }, edit: pickResolution,
                       arrive: { app.server.allModels = [row("me/late-mesh", "hunyuan3d")] })
    }

    /// An edit's typed canvas is not restored from disk, so selecting the late model must not restore again.
    func testSelectingALateModelKeepsTypedCanvasAndPrompt() throws {
        let app = AppState(startServerAtLaunch: false)
        let source = NSTemporaryDirectory() + "use-media-" + UUID().uuidString + ".png"
        addTeardownBlock { try? FileManager.default.removeItem(atPath: source) }
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 640, pixelsHigh: 640,
                                                    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: URL(fileURLWithPath: source))
        var image = ImageGenSettings()
        image.modelId = "me/late-image"
        image.sourcePath = source
        image.save()

        mount(ImageGenView().environmentObject(app.imageGen), app) { window in
            func fields(_ view: NSView) -> [NSTextField] {
                ((view as? NSTextField).map { [$0] } ?? []) + view.subviews.flatMap(fields)
            }
            guard let width = window.contentView.flatMap({ fields($0).first { $0.isEditable && $0.stringValue == "640" } }) else {
                return XCTFail("no width field")
            }
            window.makeFirstResponder(width)
            guard let editor = width.currentEditor() as? NSTextView else { return XCTFail("width is not editable") }
            editor.selectAll(nil)
            editor.insertText("768", replacementRange: editor.selectedRange())
            settle()
            typeIntoTheDraft(window)
            app.server.allModels = [row("me/late-image", "flux2")]
            settle()
            XCTAssertTrue(shown(window).contains("me/late-image"), "did not move to the saved model")
            XCTAssertEqual(width.stringValue, "768")
            let prompt = window.contentView.flatMap { find(NSTextView.self, in: $0)?.string }
            XCTAssertTrue(prompt?.contains("edited") == true)
        }
    }

    /// Generate ran with the default, so the row must not switch to the saved model until it ends.
    func testARunningGenerationKeepsItsModelOnScreen() throws {
        let app = AppState(startServerAtLaunch: false)
        // "Starting" makes a generation wait instead of launching a server.
        app.server.status = .starting
        func check<V: View, S: Encodable>(_ view: V, _ key: String, _ settings: S, _ id: String, _ architecture: String,
                                          running: () -> Bool, start: () -> Void, cancel: () -> Void) throws {
            UserDefaults.standard.set(try JSONEncoder().encode(settings), forKey: key)
            mount(view, app) { window in
                start()
                settle()
                app.server.allModels = [row(id, architecture)]
                settle()
                XCTAssertTrue(running(), "\(key) generation ended early")
                XCTAssertFalse(shown(window).contains(id), "\(key) claims the saved model mid-generation")
                cancel()
                settle()
                XCTAssertTrue(shown(window).contains(id), "\(key) did not move to it afterwards")
            }
            app.server.allModels = []
        }
        let peer = "m@studio"

        var image = ImageGenSettings()
        image.modelId = "me/late-image"
        try check(ImageGenView().environmentObject(app.imageGen), "imageGenSettings", image, image.modelId, "krea2_turbo",
                  running: { app.imageGen.isRunning },
                  start: { app.imageGen.generate(ImageGenRequest(model: .flux2Klein4B_Q4, prompt: "a fox", width: 512,
                                                                 height: 512, steps: 4, lanModelId: peer), server: app.server) },
                  cancel: { app.imageGen.cancel() })

        var video = VideoGenSettings()
        video.modelId = "me/late-video"
        try check(VideoGenView().environmentObject(app.videoGen), "videoGenSettings", video, video.modelId, "minimax_h3",
                  running: { app.videoGen.isRunning },
                  start: { app.videoGen.generate(VideoGenRequest(model: .ltx23Q4, prompt: "a fox", width: 512, height: 512,
                                                                 numFrames: 25, fps: 24, mode: .oneStage, steps: 8,
                                                                 cfgScale: 1, lanModelId: peer), server: app.server) },
                  cancel: { app.videoGen.cancel() })

        var voice = AudioGenSettings()
        voice.modelId = "me/late-voice"
        try check(VoiceGenView().environmentObject(app.audioGen), "audioGenSettings", voice, voice.modelId, "kokoro",
                  running: { app.audioGen.isRunning },
                  start: { app.audioGen.generate(AudioGenRequest(model: .qwen3TTS06B8bit, text: "hello", lanModelId: peer),
                                                 server: app.server) },
                  cancel: { app.audioGen.cancel() })

        var music = MusicGenSettings()
        music.modelId = "me/late-music"
        try check(MusicGenView().environmentObject(app.musicGen), "musicGenSettings", music, music.modelId, "yue2",
                  running: { app.musicGen.isRunning },
                  start: { app.musicGen.generate(MusicGenRequest(model: .acestepXLTurbo8bit, prompt: "a waltz",
                                                                 instrumental: true, lanModelId: peer), server: app.server) },
                  cancel: { app.musicGen.cancel() })

        var sound = SoundGenSettings()
        sound.modelId = "me/late-sound"
        try check(SoundGenView().environmentObject(app.soundGen), "soundGenSettings", sound, sound.modelId, "stable_audio3",
                  running: { app.soundGen.isRunning },
                  start: { app.soundGen.generate(SoundGenRequest(model: .stableAudio3SmallSFX, prompt: "rain", lanModelId: peer),
                                                 server: app.server) },
                  cancel: { app.soundGen.cancel() })

        var mesh = Model3DGenSettings()
        mesh.modelId = "me/late-mesh"
        try check(Model3DGenView().environmentObject(app.model3dGen), "model3dGenSettings", mesh, mesh.modelId, "hunyuan3d",
                  running: { app.model3dGen.isRunning },
                  start: { app.model3dGen.generate(Model3DGenRequest(model: .recommended, photoPath: #filePath,
                                                                     lanModelId: peer), server: app.server) },
                  cancel: { app.model3dGen.cancel() })
    }

    /// A deleted model must not hold the page, even when the choice is the default already shown.
    func testUsingAnotherModelReplacesADeletedOne() throws {
        let app = AppState(startServerAtLaunch: false)
        func replace<V: View, S: Codable>(_ view: V, _ modality: MediaModality, _ key: String,
                                          _ settings: S, _ repo: String, saved: () -> String, _ id: String) throws {
            UserDefaults.standard.set(try JSONEncoder().encode(settings), forKey: key)
            app.pickMediaModel(modality, id: repo)
            mount(view, app)
            XCTAssertEqual(saved(), id, key)
        }

        let image = ImageModelPreset.flux2Klein4B_Q4
        var imageSettings = ImageGenSettings()
        imageSettings.modelId = "me/deleted"
        try replace(ImageGenView().environmentObject(app.imageGen), .image, "imageGenSettings", imageSettings,
                    image.repo, saved: { ImageGenSettings.load().modelId }, image.id)

        let video = VideoModelPreset.ltx23Q4
        var videoSettings = VideoGenSettings()
        videoSettings.modelId = "me/deleted"
        try replace(VideoGenView().environmentObject(app.videoGen), .video, "videoGenSettings", videoSettings,
                    video.repo, saved: { VideoGenSettings.load().modelId }, video.id)

        let voice = AudioModelPreset.qwen3TTS06B8bit
        var voiceSettings = AudioGenSettings()
        voiceSettings.modelId = "me/deleted"
        try replace(VoiceGenView().environmentObject(app.audioGen), .voice, "audioGenSettings", voiceSettings,
                    voice.repo, saved: { AudioGenSettings.load().modelId }, voice.id)

        let music = MusicModelPreset.acestepXLTurbo8bit
        var musicSettings = MusicGenSettings()
        musicSettings.modelId = "me/deleted"
        try replace(MusicGenView().environmentObject(app.musicGen), .music, "musicGenSettings", musicSettings,
                    music.repo, saved: { MusicGenSettings.load().modelId }, music.id)

        let sound = SoundModelPreset.stableAudio3SmallSFX
        var soundSettings = SoundGenSettings()
        soundSettings.modelId = "me/deleted"
        try replace(SoundGenView().environmentObject(app.soundGen), .sound, "soundGenSettings", soundSettings,
                    sound.repo, saved: { SoundGenSettings.load().modelId }, sound.id)

        let mesh = Model3DModelPreset.recommended
        var meshSettings = Model3DGenSettings()
        meshSettings.modelId = "me/deleted"
        try replace(Model3DGenView().environmentObject(app.model3dGen), .mesh, "model3dGenSettings", meshSettings,
                    mesh.repo, saved: { Model3DGenSettings.load().modelId }, mesh.id)
    }

    private func find<T: NSView>(_ type: T.Type, in view: NSView) -> T? {
        (view as? T) ?? view.subviews.lazy.compactMap { self.find(type, in: $0) }.first
    }

    private func typeIntoTheDraft(_ window: NSWindow) {
        guard let editor = window.contentView.flatMap({ find(NSTextView.self, in: $0) }) else {
            return XCTFail("no text box to edit")
        }
        window.makeFirstResponder(editor)
        editor.insertText("edited", replacementRange: editor.selectedRange())
        settle()
    }

    /// Visits the pane, leaves, comes back and edits: the saved model must still be the custom one.
    private func editOnReturn<V: View>(_ view: V, _ app: AppState, key: String, _ id: String,
                                       file: StaticString = #filePath, line: UInt = #line) {
        mount(view, app)
        mount(view, app, then: typeIntoTheDraft)
        let blob = UserDefaults.standard.data(forKey: key).flatMap { String(data: $0, encoding: .utf8) } ?? ""
        let model = (try? JSONSerialization.jsonObject(with: Data(blob.utf8)) as? [String: Any])?["modelId"]
        XCTAssertTrue(blob.contains("edited"), "the edit was not saved", file: file, line: line)
        XCTAssertEqual(model as? String, id, file: file, line: line)
    }

    func testASavedCustomModelSurvivesReturningToItsPane() throws {
        let app = AppState(startServerAtLaunch: false)

        _ = try onDisk("me/my-krea", "krea2_turbo", app)
        var image = ImageGenSettings()
        image.modelId = "me/my-krea"
        image.save()
        editOnReturn(ImageGenView().environmentObject(app.imageGen), app, key: "imageGenSettings", "me/my-krea")

        _ = try onDisk("me/my-h3", "minimax_h3", app)
        var video = VideoGenSettings()
        video.modelId = "me/my-h3"
        video.save()
        editOnReturn(VideoGenView().environmentObject(app.videoGen), app, key: "videoGenSettings", "me/my-h3")

        _ = try onDisk("me/my-tts", "qwen3_tts", app)
        var voice = AudioGenSettings()
        voice.modelId = "me/my-tts"
        voice.save()
        editOnReturn(VoiceGenView().environmentObject(app.audioGen), app, key: "audioGenSettings", "me/my-tts")

        _ = try onDisk("me/my-yue", "yue2", app)
        var music = MusicGenSettings()
        music.modelId = "me/my-yue"
        music.save()
        editOnReturn(MusicGenView().environmentObject(app.musicGen), app, key: "musicGenSettings", "me/my-yue")

        _ = try onDisk("me/my-sfx", "stable_audio3", app)
        var sound = SoundGenSettings()
        sound.modelId = "me/my-sfx"
        sound.save()
        editOnReturn(SoundGenView().environmentObject(app.soundGen), app, key: "soundGenSettings", "me/my-sfx")

        // No text box here: the edit is the mesh resolution, under Advanced.
        _ = try onDisk("me/my-mesh", "hunyuan3d", app)
        var mesh = Model3DGenSettings()
        mesh.modelId = "me/my-mesh"
        mesh.showAdvanced = true
        mesh.save()
        let pane = Model3DGenView().environmentObject(app.model3dGen)
        mount(pane, app)
        mount(pane, app) { window in
            guard let control = window.contentView.flatMap({ find(NSSegmentedControl.self, in: $0) }) else {
                return XCTFail("no resolution control")
            }
            control.selectedSegment = 1
            control.sendAction(control.action, to: control.target)
            settle()
        }
        XCTAssertEqual(Model3DGenSettings.load().resolution, 256, "the edit was not saved")
        XCTAssertEqual(Model3DGenSettings.load().modelId, "me/my-mesh")
    }

    func testTheServersRowWinsAndAPeersCopyNeverStandsIn() throws {
        let app = AppState(startServerAtLaunch: false)
        _ = try onDisk("me/my-krea", "krea2_turbo", app)
        var peer = row("me/my-krea@studio", "krea2_turbo")
        peer.lanPeer = "studio"
        var other = peer
        other.architecture = "krea2_raw"
        for (rows, family) in [([other], ImageModelPreset.krea2Turbo),
                               ([peer, row("me/my-krea", "krea2_raw")], .krea2Raw)] {
            UserDefaults.standard.removeObject(forKey: "imageGenSettings")
            app.server.allModels = rows
            app.pickMediaModel(.image, id: "me/my-krea")
            mount(ImageGenView().environmentObject(app.imageGen), app)
            XCTAssertEqual(ImageGenSettings.load().modelId, "me/my-krea")
            XCTAssertEqual(ImageGenSettings.load().steps, family.settings(family.defaultQuality).steps)
        }
    }

    func testAChoiceMadeInThePaneDropsThePendingPick() throws {
        let app = AppState(startServerAtLaunch: false)
        let root = NSTemporaryDirectory() + "use-media-" + UUID().uuidString
        let downloads = DownloadManager(modelsRoot: root)
        var model = ImageModelPreset.flux2Klein4B_Q4
        var lan: String? = nil
        let pane = MediaModelChooser.pane(
            all: ImageModelPreset.all, onThisMac: [], capability: "image",
            selected: Binding(get: { model }, set: { model = $0 }),
            lanModel: Binding(get: { lan }, set: { lan = $0 }),
            capabilityOf: { _ in "" }, resolveCustom: { _ in nil }, bundleOf: { $0.bundle },
            downloads: downloads, appState: app, onDownloadFinished: {}, persist: {})
        let fake = ImageModelPreset.krea2Turbo.asCustom(id: "local/nothing")
        let choices: [(String, () -> Void)] = [
            ("local", { pane.onSelect(.krea2Turbo) }),
            // Cancelled before its task runs, so nothing is fetched.
            ("download", { pane.onDownload(fake); downloads.cancelBundle(fake.bundle) }),
            ("network", { pane.onSelectLan("some/model@studio") }),
        ]
        for (name, choose) in choices {
            app.pickMediaModel(.image, id: "me/late")
            choose()
            XCTAssertNil(app.mediaPick, name)
        }
    }

    /// Cmd-Return is Generate. The pick's row arrives afterwards and must change nothing.
    private func generateThenList<V: View>(_ view: V, _ modality: MediaModality, _ architecture: String,
                                           _ app: AppState, running: () -> Bool, cancel: () -> Void,
                                           saved: () -> String, file: StaticString = #filePath, line: UInt = #line) {
        app.pickMediaModel(modality, id: "me/late")
        mount(view, app) { window in
            let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: .command,
                                         timestamp: ProcessInfo.processInfo.systemUptime,
                                         windowNumber: window.windowNumber, context: nil,
                                         characters: "\r", charactersIgnoringModifiers: "\r",
                                         isARepeat: false, keyCode: 36)!
            _ = window.performKeyEquivalent(with: event)
            settle()
            XCTAssertTrue(running(), "Generate did not start", file: file, line: line)
            app.server.allModels = [row("me/late", architecture)]
            settle()
            XCTAssertEqual(saved(), "lan:peer/model@studio", file: file, line: line)
            cancel()
        }
        app.server.allModels = []
    }

    func testStartingAGenerationDropsThePendingPick() throws {
        let app = AppState(startServerAtLaunch: false)
        // "Starting" makes a generation wait instead of launching a server.
        app.server.status = .starting
        let lan = "lan:peer/model@studio"

        var image = ImageGenSettings()
        image.modelId = lan
        image.prompt = "a fox"
        image.save()
        generateThenList(ImageGenView().environmentObject(app.imageGen), .image, "krea2_turbo", app,
                         running: { app.imageGen.isRunning }, cancel: { app.imageGen.cancel() },
                         saved: { ImageGenSettings.load().modelId })

        var video = VideoGenSettings()
        video.modelId = lan
        video.prompt = "a fox"
        video.save()
        generateThenList(VideoGenView().environmentObject(app.videoGen), .video, "minimax_h3", app,
                         running: { app.videoGen.isRunning }, cancel: { app.videoGen.cancel() },
                         saved: { VideoGenSettings.load().modelId })

        var voice = AudioGenSettings()
        voice.modelId = lan
        voice.text = "hello"
        voice.save()
        generateThenList(VoiceGenView().environmentObject(app.audioGen), .voice, "qwen3_tts", app,
                         running: { app.audioGen.isRunning }, cancel: { app.audioGen.cancel() },
                         saved: { AudioGenSettings.load().modelId })

        var music = MusicGenSettings()
        music.modelId = lan
        music.prompt = "a waltz"
        music.instrumental = true
        music.save()
        generateThenList(MusicGenView().environmentObject(app.musicGen), .music, "yue2", app,
                         running: { app.musicGen.isRunning }, cancel: { app.musicGen.cancel() },
                         saved: { MusicGenSettings.load().modelId })

        var sound = SoundGenSettings()
        sound.modelId = lan
        sound.prompt = "rain"
        sound.save()
        generateThenList(SoundGenView().environmentObject(app.soundGen), .sound, "stable_audio3", app,
                         running: { app.soundGen.isRunning }, cancel: { app.soundGen.cancel() },
                         saved: { SoundGenSettings.load().modelId })

        let photo = NSTemporaryDirectory() + "use-media-" + UUID().uuidString + ".png"
        FileManager.default.createFile(atPath: photo, contents: Data([0x89, 0x50, 0x4e, 0x47]))
        addTeardownBlock { try? FileManager.default.removeItem(atPath: photo) }
        var mesh = Model3DGenSettings()
        mesh.modelId = lan
        mesh.photoPath = photo
        mesh.save()
        generateThenList(Model3DGenView().environmentObject(app.model3dGen), .mesh, "hunyuan3d", app,
                         running: { app.model3dGen.isRunning }, cancel: { app.model3dGen.cancel() },
                         saved: { Model3DGenSettings.load().modelId })
    }

    func testImagePaneSelectsTheClickedModelWithItsDefaults() throws {
        let app = AppState(startServerAtLaunch: false)
        let clicked = ImageModelPreset.krea2Turbo
        app.pickMediaModel(.image, id: clicked.repo)
        mount(ImageGenView().environmentObject(app.imageGen), app)

        let s = ImageGenSettings.load()
        XCTAssertEqual(s.modelId, clicked.id)
        XCTAssertEqual(s.steps, clicked.settings(clicked.defaultQuality).steps)
    }

    func testEveryOtherPaneSelectsTheClickedModel() throws {
        let app = AppState(startServerAtLaunch: false)

        let video = VideoModelPreset.minimaxH3
        app.pickMediaModel(.video, id: video.repo)
        mount(VideoGenView().environmentObject(app.videoGen), app)
        XCTAssertEqual(VideoGenSettings.load().modelId, video.id)

        let voice = AudioModelPreset.kokoro82M
        app.pickMediaModel(.voice, id: voice.repo)
        mount(VoiceGenView().environmentObject(app.audioGen), app)
        XCTAssertEqual(AudioGenSettings.load().modelId, voice.id)

        let music = MusicModelPreset.yue2_3B_8bit
        app.pickMediaModel(.music, id: music.repo)
        mount(MusicGenView().environmentObject(app.musicGen), app)
        XCTAssertEqual(MusicGenSettings.load().modelId, music.id)

        // One catalog sound model, so the saved pick starts somewhere else.
        var sound = SoundGenSettings()
        sound.modelId = "someone/other-sfx"
        sound.save()
        app.pickMediaModel(.sound, id: SoundModelPreset.stableAudio3SmallSFX.repo)
        mount(SoundGenView().environmentObject(app.soundGen), app)
        XCTAssertEqual(SoundGenSettings.load().modelId, SoundModelPreset.stableAudio3SmallSFX.id)

        let mesh = Model3DModelPreset.trellis2_8bit
        app.pickMediaModel(.mesh, id: mesh.repo)
        mount(Model3DGenView().environmentObject(app.model3dGen), app)
        XCTAssertEqual(Model3DGenSettings.load().modelId, mesh.id)
    }

    /// A user's own checkpoint is named by the server's id for its folder.
    func testCustomCheckpointIsSelectedByTheServersIdForItsFolder() throws {
        let app = AppState(startServerAtLaunch: false)
        app.server.allModels = [ModelInfo(name: "me/my-krea", quantBits: 4, layers: 0, hiddenSize: 0,
                                          vocabSize: 0, contextLength: 0, modelMaxTokens: 0, architecture: "krea2")]
        app.pickMediaModel(.image, id: "my-krea", path: "/models/me/my-krea")
        mount(ImageGenView().environmentObject(app.imageGen), app)

        XCTAssertEqual(ImageGenSettings.load().modelId, "me/my-krea")

        // A flat folder of the same last name, listed first, is a different model.
        app.server.allModels.insert(row("my-krea", "flux2"), at: 0)
        app.pickMediaModel(.image, id: "me/my-krea", path: "/models/me/my-krea")
        mount(ImageGenView().environmentObject(app.imageGen), app)

        XCTAssertEqual(ImageGenSettings.load().modelId, "me/my-krea")
    }
}
