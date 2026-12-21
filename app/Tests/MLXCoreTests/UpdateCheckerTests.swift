import XCTest
@testable import MLXCore

/// Pins the pure logic behind the in-app updater (Services/UpdateChecker.swift):
/// CalVer tag parsing/comparison, GitHub `releases/latest` JSON → `AppUpdate`
/// extraction (DMG asset pick, draft/prerelease skip), the daily auto-check
/// throttle, what a check keeps across a relaunch (fetch stubbed), and the
/// mounted-DMG app-bundle discovery used by the installer. The hdiutil mount
/// and bundle swap are exercised live.
final class UpdateCheckerTests: XCTestCase {

    // MARK: - CalVer parsing

    func testParseCalVerAcceptsTaggedAndBareForms() {
        XCTAssertEqual(UpdateChecker.parseCalVer("v26.7.1"), [26, 7, 1])
        XCTAssertEqual(UpdateChecker.parseCalVer("26.7.1"), [26, 7, 1])
        XCTAssertEqual(UpdateChecker.parseCalVer("v26.12.30"), [26, 12, 30])
    }

    func testParseCalVerRejectsMalformed() {
        XCTAssertNil(UpdateChecker.parseCalVer(""))
        XCTAssertNil(UpdateChecker.parseCalVer("v"))
        XCTAssertNil(UpdateChecker.parseCalVer("latest"))
        XCTAssertNil(UpdateChecker.parseCalVer("v26.7.1-beta"))
        XCTAssertNil(UpdateChecker.parseCalVer("26..1"))
    }

    // MARK: - Version comparison

    func testIsNewerBasicOrdering() {
        XCTAssertTrue(UpdateChecker.isNewer("v26.7.2", than: "26.7.1"))
        XCTAssertTrue(UpdateChecker.isNewer("v27.1.1", than: "26.12.9"))
        XCTAssertFalse(UpdateChecker.isNewer("v26.7.1", than: "26.7.1"))
        XCTAssertFalse(UpdateChecker.isNewer("v26.7.1", than: "26.7.2"))
    }

    /// CalVer components must compare numerically — a lexicographic compare
    /// would sort v26.10.1 BELOW v26.9.9 and the updater would go silent for
    /// the last three months of every year.
    func testIsNewerComparesNumericallyNotLexically() {
        XCTAssertTrue(UpdateChecker.isNewer("v26.10.1", than: "26.9.9"))
        XCTAssertTrue(UpdateChecker.isNewer("v26.7.10", than: "26.7.9"))
    }

    /// A build cut as a pre-release runs `26.8.10-pre-release.1` (the tag exists
    /// so the plain number stays free for the real release). It must sort BELOW
    /// the bare version, or everyone on the pre-release is stranded on it.
    func testAPreReleaseBuildIsOfferedTheRealRelease() {
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.10", than: "26.8.10-pre-release.1"))
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.11", than: "26.8.10-pre-release.1"))
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.9", than: "26.8.10-pre-release.1"))
        // Repeat pre-releases of the same number are peers, not updates.
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.10-pre-release.2", than: "26.8.10-pre-release.1"))
        // A remote tag with a suffix still never announces an update.
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.11-pre-release", than: "26.8.10"))
        // Garbage before the dash is still garbage.
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.11", than: "latest-pre-release"))
    }

    /// Component-count mismatches zero-pad instead of failing: v26.8 == 26.8.0.
    func testIsNewerZeroPadsShorterVersions() {
        XCTAssertFalse(UpdateChecker.isNewer("v26.8", than: "26.8.0"))
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.0.1", than: "26.8.0"))
    }

    /// A malformed tag (or local version) must never announce an update.
    func testIsNewerMalformedIsNeverNewer() {
        XCTAssertFalse(UpdateChecker.isNewer("latest", than: "26.7.1"))
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.0", than: "dev"))
    }

    // MARK: - Bundled llama.cpp tag (surfaced in Settings ▸ Updates)

    /// The pinned llama.cpp release must mirror `LLAMA_TAG` in
    /// `scripts/fetch-llama.sh` (the source of truth). This pins the shape
    /// (`b<digits>`) so an accidental blanking/typo is caught; keep the value
    /// itself in sync with the fetch script when bumping the engine.
    func testBundledLlamaTagIsAWellFormedRelease() {
        XCTAssertEqual(UpdateChecker.bundledLlamaTag, "b10034",
                       "keep in sync with LLAMA_TAG in scripts/fetch-llama.sh")
        XCTAssertTrue(UpdateChecker.bundledLlamaTag.hasPrefix("b"))
        XCTAssertTrue(UpdateChecker.bundledLlamaTag.dropFirst().allSatisfy(\.isNumber))
    }

    // MARK: - GitHub releases/latest JSON → AppUpdate

    private func releaseJSON(
        tag: String = "v26.9.0",
        draft: Bool = false,
        prerelease: Bool = false,
        assets: [(name: String, url: String)] = [
            ("mlx-serve-bin-macos-arm64.tar.gz",
             "https://github.com/ddalcu/mlx-serve/releases/download/v26.9.0/mlx-serve-bin-macos-arm64.tar.gz"),
            ("MLX-Serve.dmg",
             "https://github.com/ddalcu/mlx-serve/releases/download/v26.9.0/MLX-Serve.dmg"),
        ]
    ) -> Data {
        let assetJSON = assets
            .map { #"{"name":"\#($0.name)","browser_download_url":"\#($0.url)","size":1234}"# }
            .joined(separator: ",")
        return Data("""
        {
          "url": "https://api.github.com/repos/ddalcu/mlx-serve/releases/246",
          "html_url": "https://github.com/ddalcu/mlx-serve/releases/tag/\(tag)",
          "tag_name": "\(tag)",
          "name": "mlx-serve \(tag)",
          "draft": \(draft),
          "prerelease": \(prerelease),
          "body": "## \(tag) — headline\\n- bullet one",
          "assets": [\(assetJSON)]
        }
        """.utf8)
    }

    func testFindUpdateParsesLatestReleaseShape() throws {
        let update = try XCTUnwrap(
            UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(), currentVersion: "26.7.1"))
        XCTAssertEqual(update.version, "26.9.0")
        XCTAssertEqual(update.tagName, "v26.9.0")
        XCTAssertEqual(update.dmgURL.absoluteString,
                       "https://github.com/ddalcu/mlx-serve/releases/download/v26.9.0/MLX-Serve.dmg")
        XCTAssertEqual(update.releasePageURL?.absoluteString,
                       "https://github.com/ddalcu/mlx-serve/releases/tag/v26.9.0")
        XCTAssertTrue(update.releaseNotes.contains("headline"))
    }

    /// The release carries two assets (CLI tarball + app DMG) — the updater
    /// must install from the DMG, never the tarball.
    func testFindUpdatePicksTheDMGAssetNotTheTarball() throws {
        let update = try XCTUnwrap(
            UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(), currentVersion: "26.7.1"))
        XCTAssertTrue(update.dmgURL.lastPathComponent.hasSuffix(".dmg"))
    }

    /// If the exact asset name ever changes, any single .dmg asset still works.
    func testFindUpdateFallsBackToAnyDMGAsset() throws {
        let json = releaseJSON(assets: [
            ("mlx-serve-bin-macos-arm64.tar.gz", "https://example.com/x.tar.gz"),
            ("MLX-Core-renamed.dmg", "https://example.com/MLX-Core-renamed.dmg"),
        ])
        let update = try XCTUnwrap(
            UpdateChecker.findUpdate(inReleaseJSON: json, currentVersion: "26.7.1"))
        XCTAssertEqual(update.dmgURL.absoluteString, "https://example.com/MLX-Core-renamed.dmg")
    }

    func testFindUpdateNilWhenNotNewer() {
        // Same version, and a local DEV build ahead of the latest release
        // (build.sh pre-bumps Info.plist) — both must stay silent.
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(tag: "v26.9.0"),
                                              currentVersion: "26.9.0"))
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(tag: "v26.9.0"),
                                              currentVersion: "26.10.0"))
    }

    func testFindUpdateNilWithoutDMGAsset() {
        let json = releaseJSON(assets: [
            ("mlx-serve-bin-macos-arm64.tar.gz", "https://example.com/x.tar.gz"),
        ])
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: json, currentVersion: "26.7.1"))
    }

    func testFindUpdateNilForDraftOrPrerelease() {
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(draft: true),
                                              currentVersion: "26.7.1"))
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: releaseJSON(prerelease: true),
                                              currentVersion: "26.7.1"))
    }

    func testFindUpdateNilOnMalformedJSON() {
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: Data("not json".utf8),
                                              currentVersion: "26.7.1"))
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: Data("{}".utf8),
                                              currentVersion: "26.7.1"))
    }

    // MARK: - Auto-check throttle

    func testShouldAutoCheckFirstRunAndAfterInterval() {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        XCTAssertTrue(UpdateChecker.shouldAutoCheck(now: now, lastCheck: nil))
        XCTAssertFalse(UpdateChecker.shouldAutoCheck(
            now: now, lastCheck: now.addingTimeInterval(-3600)))
        XCTAssertTrue(UpdateChecker.shouldAutoCheck(
            now: now, lastCheck: now.addingTimeInterval(-25 * 3600)))
    }

    /// A clock that moved BACKWARD past the last check (NTP fix, timezone
    /// mishap) must not wedge the throttle shut for days.
    func testShouldAutoCheckRecoversFromFutureLastCheck() {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        XCTAssertTrue(UpdateChecker.shouldAutoCheck(
            now: now, lastCheck: now.addingTimeInterval(48 * 3600)))
    }

    // MARK: - Relative "last checked"

    func testRelativeLastCheckNilWithoutATimestamp() {
        XCTAssertNil(UpdateChecker.relativeLastCheck(now: Date(), last: nil))
    }

    /// Same backward-clock case as the throttle: a future stamp reads as
    /// "now", never as "in 2 hours".
    func testRelativeLastCheckClampsFutureTimestamps() {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let atNow = UpdateChecker.relativeLastCheck(now: now, last: now)
        XCTAssertEqual(UpdateChecker.relativeLastCheck(now: now, last: now.addingTimeInterval(2 * 3600)), atNow)
        XCTAssertNotEqual(UpdateChecker.relativeLastCheck(now: now, last: now.addingTimeInterval(-3 * 86400)), atNow)
    }

    // MARK: - Check-for-updates menu prompt

    func testCheckPromptMapsEveryOutcome() {
        let update = AppUpdate(
            version: "26.9.0", tagName: "v26.9.0",
            dmgURL: URL(string: "https://example.com/MLX-Serve.dmg")!,
            releaseNotes: "", releasePageURL: nil)
        XCTAssertEqual(
            UpdateCheckPrompt.outcome(update: update, phase: .idle, currentVersion: "26.8.0"),
            .update(version: "26.9.0"))
        XCTAssertEqual(
            UpdateCheckPrompt.outcome(update: nil, phase: .failed("offline"), currentVersion: "26.8.0"),
            .failed("offline"))
        XCTAssertEqual(
            UpdateCheckPrompt.outcome(update: nil, phase: .upToDate, currentVersion: "26.8.0"),
            .upToDate(currentVersion: "26.8.0"))
        XCTAssertNil(
            UpdateCheckPrompt.outcome(update: nil, phase: .checking, currentVersion: "26.8.0"),
            "a check that never ran has no outcome to report")
        XCTAssertNil(
            UpdateCheckPrompt.outcome(update: nil, phase: .downloading(0.4), currentVersion: "26.8.0"),
            "an install in flight must not be reported as an up-to-date check")
    }

    // MARK: - Installer helpers

    private func makeTempDir() throws -> URL {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("updater-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testFindAppBundleLocatesTheAppInsideAMountedDMG() throws {
        let mount = try makeTempDir()
        // DMGs also contain the /Applications symlink + hidden metadata; the
        // finder must return the one real .app bundle.
        try FileManager.default.createDirectory(
            at: mount.appendingPathComponent("MLX-Serve.app"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: mount.appendingPathComponent("Applications"),
            withDestinationURL: URL(fileURLWithPath: "/Applications"))
        let found = UpdateChecker.findAppBundle(inMountedDMG: mount)
        XCTAssertEqual(found?.lastPathComponent, "MLX-Serve.app")
    }

    func testFindAppBundleNilWhenNoAppPresent() throws {
        let mount = try makeTempDir()
        XCTAssertNil(UpdateChecker.findAppBundle(inMountedDMG: mount))
    }

    /// Replaceable = a real .app bundle in a writable parent (the installed
    /// /Applications case). A `swift test`/xctest host or a dev binary under
    /// .build must return nil so the installer falls back to opening the DMG.
    func testInstallTargetRequiresARealAppBundle() throws {
        let dir = try makeTempDir()
        let app = dir.appendingPathComponent("MLX-Serve.app")
        try FileManager.default.createDirectory(at: app, withIntermediateDirectories: true)
        XCTAssertEqual(UpdateChecker.installTarget(for: app), app)
        XCTAssertNil(UpdateChecker.installTarget(
            for: dir.appendingPathComponent("not-a-bundle")))
    }

    /// The update lands under the DMG's app name, so a renamed bundle replaces the old one.
    func testInstallDestinationTakesTheNewAppName() {
        let old = URL(fileURLWithPath: "/Applications/MLX-Serve.app")
        XCTAssertEqual(UpdateChecker.installDestination(replacing: old, newAppName: "MLX-Serve.app").path,
                       "/Applications/MLX-Serve.app")
    }

    // MARK: - Beta channel (pre-releases)

    func testTheBetaChannelOrdersPreReleasesBelowTheirRelease() {
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.11-pre-release.1", than: "26.8.10", includePrereleases: true))
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.10-pre-release.2", than: "26.8.10-pre-release.1", includePrereleases: true))
        XCTAssertTrue(UpdateChecker.isNewer("v26.8.10", than: "26.8.10-pre-release.2", includePrereleases: true))
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.10-pre-release.1", than: "26.8.10", includePrereleases: true))
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.11-beta", than: "26.8.10", includePrereleases: true),
                       "only the release flow's own suffix is a version")
        XCTAssertFalse(UpdateChecker.isNewer("v26.8.11-pre-release.1", than: "26.8.10"),
                       "the stable channel never offers a pre-release")
    }

    private func releasesJSON(_ releases: [(tag: String, prerelease: Bool, draft: Bool)]) -> Data {
        let items = releases.map { r in
            String(decoding: releaseJSON(tag: r.tag, draft: r.draft, prerelease: r.prerelease), as: UTF8.self)
        }
        return Data("[\(items.joined(separator: ","))]".utf8)
    }

    func testTheBetaChannelPicksTheNewestReleaseOrPreRelease() throws {
        let list = releasesJSON([
            ("v26.11.5-pre-release.2", true, true),
            ("v26.11.5-pre-release.1", true, false),
            ("v26.11.4", false, false),
            ("v26.11.4-pre-release.1", true, false),
        ])
        let beta = try XCTUnwrap(UpdateChecker.findUpdate(inReleaseJSON: list, currentVersion: "26.11.4",
                                                          includePrereleases: true))
        XCTAssertEqual(beta.tagName, "v26.11.5-pre-release.1", "a draft is never offered")
        XCTAssertNil(UpdateChecker.findUpdate(inReleaseJSON: list, currentVersion: "26.11.4"))
        XCTAssertEqual(UpdateChecker.findUpdate(inReleaseJSON: list, currentVersion: "26.11.3")?.tagName, "v26.11.4")
    }

    @MainActor
    func testTheBetaChannelChecksTheReleaseList() async throws {
        let list = releasesJSON([("v99.1.1-pre-release.1", true, false), ("v99.1.0", false, false)])
        let saved = UserDefaults.standard.object(forKey: UpdateChecker.includePrereleasesKey)
        UserDefaults.standard.set(true, forKey: UpdateChecker.includePrereleasesKey)
        defer { UserDefaults.standard.set(saved, forKey: UpdateChecker.includePrereleasesKey) }
        try await withStubbedRelease(status: 200, body: list) {
            let found = await UpdateChecker().check()
            XCTAssertEqual(found?.tagName, "v99.1.1-pre-release.1")
            XCTAssertEqual(ReleaseStub.lastURL, UpdateChecker.releasesURL)
        }
    }

    @MainActor
    func testTurningBetaOnDuringACheckStillReadsTheList() async throws {
        let saved = UserDefaults.standard.object(forKey: UpdateChecker.includePrereleasesKey)
        UserDefaults.standard.set(false, forKey: UpdateChecker.includePrereleasesKey)
        defer {
            UserDefaults.standard.set(saved, forKey: UpdateChecker.includePrereleasesKey)
            ReleaseStub.bodies = [:]
            ReleaseStub.onLoad = nil
        }
        ReleaseStub.bodies = [UpdateChecker.releasesURL: releasesJSON([("v99.1.1-pre-release.1", true, false)])]
        ReleaseStub.onLoad = { url in
            if url == UpdateChecker.latestReleaseURL {
                UserDefaults.standard.set(true, forKey: UpdateChecker.includePrereleasesKey)
            }
        }
        try await withStubbedRelease(status: 200, body: releaseJSON(tag: "v99.1.0")) {
            let found = await UpdateChecker().check()
            XCTAssertEqual(found?.tagName, "v99.1.1-pre-release.1")
        }
    }

    @MainActor
    func testLeavingTheBetaChannelDropsAPreReleaseOffer() {
        let checker = UpdateChecker()
        let saved = UserDefaults.standard.object(forKey: UpdateChecker.includePrereleasesKey)
        let savedRelease = UserDefaults.standard.object(forKey: UpdateChecker.lastReleaseKey)
        defer {
            UserDefaults.standard.set(saved, forKey: UpdateChecker.includePrereleasesKey)
            UserDefaults.standard.set(savedRelease, forKey: UpdateChecker.lastReleaseKey)
        }
        UserDefaults.standard.set(releasesJSON([("v99.1.1-pre-release.1", true, false)]),
                                  forKey: UpdateChecker.lastReleaseKey)
        checker.includePrereleases = true
        XCTAssertEqual(checker.available?.tagName, "v99.1.1-pre-release.1")
        checker.includePrereleases = false
        XCTAssertNil(checker.available)
    }

    // MARK: - Relaunch and failed checks

    /// The check runs once a day, so a relaunch inside that day still shows what it found.
    @MainActor
    func testAFoundUpdateSurvivesARelaunch() async throws {
        let body = releaseJSON(tag: "v99.1.1", assets: [("MLX-Serve.dmg", "https://example.invalid/MLX-Serve.dmg")])
        try await withStubbedRelease(status: 200, body: body) {
            let found = await UpdateChecker().check()
            XCTAssertNotNil(found)
            XCTAssertEqual(UpdateChecker().available, found)
        }
    }

    /// A check that got no answer must not close the daily throttle.
    @MainActor
    func testAFailedCheckLeavesTheDailyThrottleOpen() async throws {
        try await withStubbedRelease(status: 503, body: Data()) {
            await UpdateChecker().check()
            XCTAssertNil(UserDefaults.standard.object(forKey: UpdateChecker.lastCheckKey))
        }
    }

    /// A user-initiated check that found nothing shows `.upToDate` briefly,
    /// then drops back to `.idle`, so the tray card is not permanent.
    @MainActor
    func testUpToDatePhaseDropsBackToIdle() async throws {
        let checker = UpdateChecker(upToDateDisplay: 0.1)
        try await withStubbedRelease(status: 200, body: releaseJSON(tag: "v0.0.0")) {
            _ = await checker.check(userInitiated: true)
            XCTAssertEqual(checker.phase, .upToDate)
            let deadline = Date().addingTimeInterval(2)
            while checker.phase != .idle && Date() < deadline {
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            XCTAssertEqual(checker.phase, .idle)
        }
    }

    /// A second Check Now inside the display window owns the `.upToDate` it
    /// just set: the first check's timer must not clear it early.
    @MainActor
    func testAnEarlierChecksTimerDoesNotClearALaterUpToDate() async throws {
        let checker = UpdateChecker(upToDateDisplay: 0.6)
        try await withStubbedRelease(status: 200, body: releaseJSON(tag: "v0.0.0")) {
            _ = await checker.check(userInitiated: true)
            try await Task.sleep(nanoseconds: 350_000_000)
            _ = await checker.check(userInitiated: true)
            // The first timer would have fired by now (0.7 s after it started).
            try await Task.sleep(nanoseconds: 350_000_000)
            XCTAssertEqual(checker.phase, .upToDate)
        }
    }

    // MARK: - In-flight state

    /// Every in-flight phase is busy and every resting one is not: the tray
    /// card, Settings and both entry points read this one predicate.
    func testIsBusyCoversExactlyTheInFlightPhases() {
        for phase: UpdateChecker.Phase in [.checking, .downloading(0.4), .installing] {
            XCTAssertTrue(UpdateChecker.isBusy(phase), "\(phase)")
        }
        for phase: UpdateChecker.Phase in [.idle, .upToDate, .failed("x")] {
            XCTAssertFalse(UpdateChecker.isBusy(phase), "\(phase)")
        }
    }

    /// An install asked for while a check is in flight must leave the check
    /// alone rather than switch the phase to `.downloading` under it.
    @MainActor
    func testInstallDoesNotRunDuringACheck() async throws {
        // A DMG URL that fails offline: if the guard is missing, the install
        // fails fast here instead of fetching a real DMG and opening it in Finder.
        let update = try XCTUnwrap(try UpdateChecker.findUpdate(
            inReleaseJSON: releaseJSON(tag: "v99.1.0",
                                       assets: [("MLX-Serve.dmg", "file:///nonexistent/MLX-Serve.dmg")]),
            currentVersion: "0.0.0"))
        let checker = UpdateChecker()
        checker.available = update
        checker.phase = .checking
        await checker.downloadAndInstall()
        XCTAssertEqual(checker.phase, .checking)
    }

    @MainActor
    private func withStubbedRelease(status: Int, body: Data, _ run: () async throws -> Void) async throws {
        let keys = [UpdateChecker.lastCheckKey, UpdateChecker.lastReleaseKey]
        let saved = keys.map { UserDefaults.standard.object(forKey: $0) }
        keys.forEach { UserDefaults.standard.removeObject(forKey: $0) }
        ReleaseStub.status = status
        ReleaseStub.body = body
        URLProtocol.registerClass(ReleaseStub.self)
        defer {
            URLProtocol.unregisterClass(ReleaseStub.self)
            for (key, value) in zip(keys, saved) { UserDefaults.standard.set(value, forKey: key) }
        }
        try await run()
    }
}

private final class ReleaseStub: URLProtocol {
    nonisolated(unsafe) static var status = 200
    nonisolated(unsafe) static var body = Data()
    nonisolated(unsafe) static var lastURL: URL?
    nonisolated(unsafe) static var bodies: [URL: Data] = [:]
    nonisolated(unsafe) static var onLoad: ((URL?) -> Void)?
    override class func canInit(with request: URLRequest) -> Bool {
        request.url == UpdateChecker.latestReleaseURL || request.url == UpdateChecker.releasesURL
    }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        Self.lastURL = request.url
        Self.onLoad?(request.url)
        let response = HTTPURLResponse(url: request.url!, statusCode: Self.status, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: request.url.flatMap { Self.bodies[$0] } ?? Self.body)
        client?.urlProtocolDidFinishLoading(self)
    }
}
