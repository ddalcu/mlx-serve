import SwiftUI
import XCTest
@testable import MLXCore

/// "Use" on a media model opens its pane with THAT model selected, not the one the pane saved last.
@MainActor
final class UseMediaModelTests: XCTestCase {
    private let keys = ["imageGenSettings", "videoGenSettings", "audioGenSettings",
                        "musicGenSettings", "soundGenSettings", "model3dGenSettings"]
    private var saved: [String: Data] = [:]

    override func setUp() {
        super.setUp()
        _ = NSApplication.shared
        saved = keys.reduce(into: [:]) { $0[$1] = UserDefaults.standard.data(forKey: $1) }
        keys.forEach { UserDefaults.standard.removeObject(forKey: $0) }
    }

    override func tearDown() {
        keys.forEach { UserDefaults.standard.set(saved[$0], forKey: $0) }
        super.tearDown()
    }

    /// Mounts a pane and lets its hydrate and deferred work run.
    private func mount<V: View>(_ view: V, _ app: AppState) {
        let host = NSHostingView(rootView: view
            .environmentObject(app).environmentObject(app.server).environmentObject(app.downloads))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 900, height: 700),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        window.contentView = nil
        window.close()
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
    }
}
