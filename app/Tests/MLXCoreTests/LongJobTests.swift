import XCTest
@testable import MLXCore

@MainActor
final class LongJobTests: XCTestCase {
    private let t0 = Date(timeIntervalSince1970: 0)

    func testOnlyALongUncancelledBackgroundJobIsAnnounced() {
        func announces(after seconds: TimeInterval, appActive: Bool = false, cancelled: Bool = false,
                       reset: Bool = false) -> Bool {
            var job = LongJob()
            job.running(now: t0)
            job.running(now: t0.addingTimeInterval(seconds - 1))  // progress must not restart the clock
            if reset { job.reset() }
            return job.ended(.image, now: t0.addingTimeInterval(seconds),
                             appActive: appActive, cancelled: cancelled) != nil
        }
        XCTAssertTrue(announces(after: 20))
        XCTAssertFalse(announces(after: 5))
        XCTAssertFalse(announces(after: 20, appActive: true))
        XCTAssertFalse(announces(after: 20, cancelled: true))
        XCTAssertFalse(announces(after: 20, reset: true))
    }

    func testAResultIsNamedWithItsPromptAndTimeAndOpensItsPage() {
        var job = LongJob()
        job.prompt = "A red fox\nin snow"
        job.running(now: t0)
        let ready = job.ended(.video, file: "/x/clip.mp4", now: t0.addingTimeInterval(230),
                              appActive: false, cancelled: false)
        XCTAssertEqual(ready, JobNotification(identifier: "job.video", title: "Video ready",
                                              body: "A red fox in snow · 4 min", route: .video, file: "/x/clip.mp4"))

        let failed = JobNotification.generation(.song, prompt: "jazz", seconds: 40, file: nil,
                                                failure: "Out of memory.\nstack trace")
        XCTAssertEqual(failed.title, "Couldn't make the song")
        XCTAssertEqual(failed.body, "Out of memory.")
        XCTAssertEqual(failed.route, .song)

        XCTAssertEqual(JobNotification.clipped("a lighthouse on a cliff, at dusk", to: 26), "a lighthouse on a cliff…")
        XCTAssertEqual(JobNotification.generation(.model3d, prompt: "", seconds: 45, file: nil, failure: nil).body, "45 sec")
    }

    func testSpeechMadeForAnotherPageReturnsThere() {
        var job = LongJob()
        job.opens = .video
        job.running(now: t0)
        let ready = job.ended(.speech, now: t0.addingTimeInterval(20), appActive: false, cancelled: false)
        XCTAssertEqual(ready?.title, "Speech ready")
        XCTAssertEqual(ready?.route, .video)
    }

    func testDownloadsOpenModelsAndFailedOnesOpenDownloads() {
        let ready = JobNotification.download(repo: "acme/kokoro", name: "Kokoro", failure: nil)
        XCTAssertEqual(ready.title, "Kokoro is ready to use")
        XCTAssertEqual(ready.route, .models)
        let failed = JobNotification.download(repo: "acme/kokoro", name: "Kokoro",
                                              failure: "The network connection was lost.")
        XCTAssertEqual(failed.title, "Kokoro didn't finish downloading")
        XCTAssertEqual(failed.route, .downloads)
        XCTAssertEqual(ready.identifier, failed.identifier, "a retry replaces the old failure")
        XCTAssertNotEqual(ready.identifier,
                          JobNotification.download(repo: "acme/other", name: "Other", failure: nil).identifier)
    }

    func testSilencingAKindLeavesTheOtherOnAndOldSettingsStartOn() throws {
        var options = try JSONDecoder().decode(ServerOptions.self, from: Data("{}".utf8))
        XCTAssertTrue(options.notifyCreations)
        XCTAssertTrue(options.notifyDownloads)

        options[keyPath: NotificationRoute.video.setting] = false  // what the button does
        XCTAssertFalse(options[keyPath: NotificationRoute.song.setting])
        XCTAssertTrue(options[keyPath: NotificationRoute.downloads.setting])

        options = ServerOptions()
        options[keyPath: NotificationRoute.models.setting] = false
        XCTAssertFalse(options[keyPath: NotificationRoute.downloads.setting])
        XCTAssertTrue(options[keyPath: NotificationRoute.model3d.setting])

        let saved = try JSONDecoder().decode(ServerOptions.self, from: JSONEncoder().encode(options))
        XCTAssertFalse(saved.notifyDownloads)
    }

    func testAttachingAThumbnailLeavesTheUsersFileInPlace() async throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).png")
        let png = try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhWpXSQAAAABJRU5ErkJggg=="))
        try png.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }

        let made = await JobNotification.attachment(for: file)
        let attachment = try XCTUnwrap(made)
        try? FileManager.default.removeItem(at: attachment.url)  // what the system does with it
        XCTAssertEqual(try Data(contentsOf: file), png)
    }
}
