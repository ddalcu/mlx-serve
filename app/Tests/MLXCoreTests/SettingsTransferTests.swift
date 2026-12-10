import XCTest
@testable import MLXCore

final class SettingsTransferTests: XCTestCase {
    private func tuned() -> ServerOptions {
        var o = ServerOptions()
        o.port = 9001
        o.ctxSize = 65536
        o.kvQuant = .int8
        o.maxConcurrent = 4
        o.lanName = "studio"
        o.sandbox.network = false
        return o
    }

    private let profile = GenerationDefaults(rules: [
        "temperature": .init(value: .number(0.3)),
        "enable_thinking": .init(value: .boolean(true), ignoreClient: true),
    ])

    func testRoundTripRestoresEverySettingAndTheRequestDefaults() throws {
        let data = try SettingsTransfer.export(tuned(), generationDefaults: profile)
        let restored = try SettingsTransfer.read(data, keeping: ServerOptions())
        XCTAssertEqual(restored.options, tuned())
        XCTAssertEqual(restored.generationDefaults, profile)
    }

    func testExportLeavesCredentialsOutAndImportKeepsThisMacs() throws {
        var source = tuned()
        source.apiKey = "sk-exported-secret"
        source.telegram.botToken = "123:exported-token"
        let data = try SettingsTransfer.export(source, generationDefaults: profile)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertFalse(text.contains("sk-exported-secret"))
        XCTAssertFalse(text.contains("exported-token"))

        var here = ServerOptions()
        here.apiKey = "sk-local"
        here.telegram.botToken = "456:local"
        let restored = try SettingsTransfer.read(data, keeping: here)
        XCTAssertEqual(restored.options.apiKey, "sk-local")
        XCTAssertEqual(restored.options.telegram.botToken, "456:local")
        XCTAssertEqual(restored.options.port, 9001)
    }

    func testImportKeepsThisMacsTelegramBlockAndVoiceClip() throws {
        var source = ServerOptions()
        source.telegram.enabled = true
        source.telegram.agentMode = true
        source.telegram.allowedChatIds = [42]
        source.voiceClonePath = "/elsewhere/voice-clone.wav"
        source.voiceCloneLabel = "elsewhere"
        let data = try SettingsTransfer.export(source, generationDefaults: profile)

        var here = ServerOptions()
        here.telegram.allowedChatIds = [7]
        here.voiceClonePath = "/here/voice-clone.wav"
        let restored = try SettingsTransfer.read(data, keeping: here).options
        XCTAssertEqual(restored.telegram, here.telegram, "a file cannot point this Mac's bot at another chat")
        XCTAssertEqual(restored.voiceClonePath, here.voiceClonePath)
        XCTAssertEqual(restored.voiceCloneLabel, here.voiceCloneLabel)
    }

    func testMissingAndUnknownKeysAreTolerated() throws {
        let json = #"{"format":"mlx-serve-settings","version":1,"settings":{"port":8123,"someFutureField":true}}"#
        let restored = try SettingsTransfer.read(Data(json.utf8), keeping: ServerOptions())
        var expected = ServerOptions()
        expected.port = 8123
        XCTAssertEqual(restored.options, expected)
        XCTAssertNil(restored.generationDefaults, "a file without request defaults leaves them alone")
    }

    func testAnythingElseIsRefusedByName() {
        let cases: [(String, SettingsTransfer.ImportError)] = [
            ("not json", .unreadable),
            (#"{"port":8123}"#, .notSettingsFile),
            (#"{"format":"mlx-serve-settings","version":2,"settings":{}}"#, .newerVersion(2)),
            (#"{"format":"mlx-serve-settings","version":1,"settings":{"port":"x"}}"#, .unreadable),
            (#"{"format":"mlx-serve-settings","version":1,"settings":{},"generationDefaults":{"temperature":{"value":99}}}"#, .unreadable),
        ]
        for (json, expected) in cases {
            XCTAssertThrowsError(try SettingsTransfer.read(Data(json.utf8), keeping: ServerOptions()), json) {
                XCTAssertEqual($0 as? SettingsTransfer.ImportError, expected, json)
            }
        }
    }

    func testOutOfRangeCountsAreClampedToWhatSettingsCanSet() throws {
        let json = #"""
        {"format":"mlx-serve-settings","version":1,"settings":{
          "port":0,"pldDraftLen":99,"pldKeyLen":0,"maxConcurrent":-3,"maxResidentModels":50,
          "prefixCacheEntries":0,"aneSlots":9,"tokenizeCacheEntries":-1,"llamaCacheEntries":20,"llamaMtpDrafts":40}}
        """#
        var here = ServerOptions()
        here.port = 8124
        let o = try SettingsTransfer.read(Data(json.utf8), keeping: here).options
        XCTAssertEqual(o.port, 8124, "port 0 cannot be listened on: this Mac's port stays")
        XCTAssertEqual(o.pldDraftLen, ServerOptions.Bounds.pldDraftLen.upperBound)
        XCTAssertEqual(o.pldKeyLen, ServerOptions.Bounds.pldKeyLen.lowerBound)
        XCTAssertEqual(o.maxConcurrent, ServerOptions.Bounds.maxConcurrent.lowerBound)
        XCTAssertEqual(o.maxResidentModels, ServerOptions.Bounds.maxResidentModels.upperBound)
        XCTAssertEqual(o.prefixCacheEntries, ServerOptions.Bounds.prefixCacheEntries.lowerBound)
        XCTAssertEqual(o.aneSlots, ServerOptions.Bounds.aneSlots.upperBound)
        XCTAssertEqual(o.tokenizeCacheEntries, ServerOptions.Bounds.tokenizeCacheEntries.lowerBound)
        XCTAssertEqual(o.llamaCacheEntries, ServerOptions.Bounds.llamaCacheEntries.upperBound)
        XCTAssertEqual(o.llamaMtpDrafts, ServerOptions.Bounds.llamaMtpDrafts.upperBound)
    }

    func testDefaultsSitInsideTheBounds() {
        let o = ServerOptions()
        XCTAssertEqual(o.clampedToBounds(keepingPort: 1), o)
    }
}
