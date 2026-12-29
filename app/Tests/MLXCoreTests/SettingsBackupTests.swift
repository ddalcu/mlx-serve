import XCTest
@testable import MLXCore

final class SettingsBackupTests: XCTestCase {
    private let suite = "SettingsBackupTests.\(UUID())"
    private lazy var prefs = UserDefaults(suiteName: suite)!
    private let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

    override func tearDown() {
        prefs.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: file)
        super.tearDown()
    }

    private func backup() throws -> Data {
        var source = ServerOptions()
        source.maxConcurrent = 7
        source.apiKey = "private-key"
        source.telegram.botToken = "private-token"
        source.voiceSilenceTimeout = 2.5
        source.voiceClonePath = "/Users/private-user/clip"
        source.decodeAttnQuantChoice = nil
        source.autoSummarizeChats = false
        prefs.set(true, forKey: InterfacePrefKey.compactMode)
        prefs.set(true, forKey: InterfacePrefKey.terminalClipboard)
        let rules = GenerationDefaults(rules: ["top_k": .init(value: .number(32), ignoreClient: true)])
        return try SettingsBackup.export(source, generation: rules, defaults: prefs)
    }

    func testRoundTrip() throws {
        let data = try backup()
        XCTAssertEqual(data, try backup())
        prefs.set(false, forKey: InterfacePrefKey.compactMode)
        var current = ServerOptions()
        current.decodeAttnQuantChoice = true
        let restored = try SettingsBackup.read(data).apply(to: current, defaults: prefs, path: file.path)
        XCTAssertEqual(restored.voiceSilenceTimeout, 2.5)
        XCTAssertEqual(restored.maxConcurrent, 7)
        XCTAssertNil(restored.decodeAttnQuantChoice)
        XCTAssertFalse(restored.autoSummarizeChats)
        XCTAssertTrue(prefs.bool(forKey: InterfacePrefKey.compactMode))
        let rules = try GenerationDefaultsFile.load(path: file.path)
        XCTAssertEqual(rules.rules["top_k"], .init(value: .number(32), ignoreClient: true))
    }

    func testOlderBackupOnlyReplacesPresentOptions() throws {
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: backup()) as? [String: Any])
        json["options"] = ["maxConcurrent": 3, "future": ["extra": true], "decodeAttnQuant": false] as [String: Any]
        let input = try SettingsBackup.read(JSONSerialization.data(withJSONObject: json))
        var local = ServerOptions()
        local.pldDraftLen = 9
        local.decodeAttnQuantChoice = true
        local.telegram.allowedChatIds = [9_007_199_254_740_993]
        let restored = try input.apply(to: local, defaults: prefs, path: file.path)
        local.maxConcurrent = 3
        XCTAssertEqual(restored, local)
    }

    func testOlderInterfaceKeepsMissingPreferences() throws {
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: backup()) as? [String: Any])
        json["interface"] = ["compactMode": false]
        prefs.set("dark", forKey: InterfacePrefKey.appearanceMode)
        let input = try SettingsBackup.read(JSONSerialization.data(withJSONObject: json))
        _ = try input.apply(to: .init(), defaults: prefs, path: file.path)
        XCTAssertFalse(prefs.bool(forKey: InterfacePrefKey.compactMode))
        XCTAssertEqual(prefs.string(forKey: InterfacePrefKey.appearanceMode), "dark")
    }

    func testRejectsInvalidOptionsBeforeMigrationCanNormalizeThem() throws {
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: backup()) as? [String: Any])
        var options = try XCTUnwrap(json["options"] as? [String: Any])
        let invalid: [String: Any] = [
            "prefixCacheEntries": 0, "pleGather": "bogus", "enablePLD": NSNull(),
            "pldDraftLen": 17, "pldKeyLen": 0, "mtpDepth": 7, "aneSlots": 5,
            "maxResidentModels": 0, "llamaCacheEntries": 9, "llamaMtpDrafts": -1,
            "llamaUbatch": 1025, "prefillChunk": 42, "tokenizeCacheEntries": 33,
            "ctxSize": -1, "idleEvictSecs": -1,
        ]
        for (key, value) in invalid {
            let original = options.updateValue(value, forKey: key)
            json["options"] = options
            XCTAssertThrowsError(try SettingsBackup.read(JSONSerialization.data(withJSONObject: json)), key)
            options[key] = original
        }
    }

    func testLocalSettingsStayLocal() throws {
        let data = try backup()
        let text = String(decoding: data, as: UTF8.self)
        for key in ["private-", "apiKey", "telegram", "sandbox", "lanShareEnabled", "terminalClipboard", "voiceClonePath"] {
            XCTAssertFalse(text.contains(key), key)
        }
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var options = try XCTUnwrap(json["options"] as? [String: Any])
        options.merge(["host": "0.0.0.0", "apiKeyStrict": false, "apiKey": "foreign",
                       "sandbox": ["enabled": false], "lanShareEnabled": true, "enableRecall": true,
                       "clusterCoordinator": "foreign", "telegram": ["enabled": true]]) { _, new in new }
        json["options"] = options
        var local = ServerOptions()
        local.apiKey = "local"
        local.apiKeyStrict = true
        local.sandbox.enabled = true
        local.host = "127.0.0.1"
        local.maxConcurrent = 7
        local.autoSummarizeChats = false
        local.voiceSilenceTimeout = 2.5
        prefs.set(false, forKey: InterfacePrefKey.terminalClipboard)
        let input = try SettingsBackup.read(JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(try input.apply(to: local, defaults: prefs, path: file.path), local)
        XCTAssertFalse(prefs.bool(forKey: InterfacePrefKey.terminalClipboard))
    }

    func testRejectsBrokenBackups() throws {
        let data = try backup()
        let original = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for (key, value) in ["version": 99, "format": "other", "generation": ["top_k": ["value": -3]],
                             "options": ["maxConcurrent": "7"], "interface": ["compactMode": 42]] as [String: Any] {
            var json = original
            json[key] = value
            XCTAssertThrowsError(try SettingsBackup.read(JSONSerialization.data(withJSONObject: json)), key)
        }
        XCTAssertThrowsError(try SettingsBackup.read(Data("{}".utf8)))
        XCTAssertThrowsError(try SettingsBackup.read(Data(data.dropLast())))
        for count in [0, 65] {
            var json = original
            var options = try XCTUnwrap(json["options"] as? [String: Any])
            options["maxConcurrent"] = count
            json["options"] = options
            XCTAssertThrowsError(try SettingsBackup.read(JSONSerialization.data(withJSONObject: json)))
        }
    }

    func testWriteFailureLeavesPreferencesUntouched() throws {
        let input = try SettingsBackup.read(backup())
        prefs.set(false, forKey: InterfacePrefKey.compactMode)
        try Data().write(to: file)
        XCTAssertThrowsError(try input.apply(to: .init(), defaults: prefs, path: file.appendingPathComponent("bad").path))
        XCTAssertFalse(prefs.bool(forKey: InterfacePrefKey.compactMode))
    }
}
