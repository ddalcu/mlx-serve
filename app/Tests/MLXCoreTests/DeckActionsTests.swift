import XCTest
@testable import MLXCore

/// What the player deck's keys do, in either look, with AI Radio off and on.
final class DeckActionsTests: XCTestCase {

    /// The radio owns playback while it runs: it locks the keys that pick the next track and takes Stop and Next.
    func testEveryKeyRoutesTheSameInBothLooks() {
        let off: [DeckKey: DeckRoute] = [
            .previous: .own, .playPause: .own, .stop: .own, .next: .own, .shuffle: .own, .repeatAll: .own,
            .export: .own, .reveal: .own, .radio: .radio, .historyRow: .own,
        ]
        let on: [DeckKey: DeckRoute] = [
            .previous: .locked, .playPause: .own, .stop: .radio, .next: .radio, .shuffle: .locked, .repeatAll: .locked,
            .export: .own, .reveal: .own, .radio: .radio, .historyRow: .locked,
        ]
        XCTAssertEqual(Set(off.keys), Set(DeckKey.allCases), "every key has a row in the table")
        for key in DeckKey.allCases {
            XCTAssertEqual(key.route(radioOn: false), off[key], "\(key), radio off")
            XCTAssertEqual(key.route(radioOn: true), on[key], "\(key), radio on")
        }
    }

    @MainActor
    func testVoicePreviewStopsAndNextMusicTrackStillUsesRadio() async throws {
        let player = AudioClipPlayer()
        player.volume = 0
        let clip = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
        try AudioReference.wavData(fromMonoFloat: Array(repeating: 0, count: 2400), sampleRate: 24000).write(to: clip)
        let savedAutoNext = player.autoNext
        defer {
            player.stop()
            player.autoNext = savedAutoNext
            try? FileManager.default.removeItem(at: clip)
        }
        player.queue = [clip.path]
        player.autoNext = true
        var finishes = 0
        for once in [true, false] {
            player.onNaturalFinish = { finishes += 1; return !once }
            player.play(clip.path, once: once)
            XCTAssertEqual(player.playingPath, clip.path)
            for _ in 0..<100 where player.playingPath != nil {
                try await Task.sleep(for: .milliseconds(20))
            }
            XCTAssertNil(player.playingPath)
            XCTAssertEqual(finishes, once ? 0 : 1)
        }
    }

    func testOnlyTheLockedRouteLocks() {
        XCTAssertTrue(DeckKey.shuffle.isLocked(radioOn: true))
        XCTAssertFalse(DeckKey.shuffle.isLocked(radioOn: false))
        XCTAssertFalse(DeckKey.stop.isLocked(radioOn: true), "Stop goes to the radio, it is not locked")
    }
}
