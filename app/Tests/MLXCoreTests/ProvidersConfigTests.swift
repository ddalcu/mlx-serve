import XCTest
@testable import MLXCore

/// Providers, app side: the file codec the server reads, the row validation
/// that mirrors the server's, and provider rows landing in their own picker
/// group rather than under "On Your Network".
final class ProvidersConfigTests: XCTestCase {

    func testAnthropicProtocolIsEditableAndRoundTrips() throws {
        let data = Data(#"[{"name":"claude","url":"https://api.anthropic.com/v1","protocol":"anthropic"}]"#.utf8)
        let entry = try XCTUnwrap(ProvidersFile.decode(data).first)
        XCTAssertEqual(entry.apiProtocol, "anthropic")
        let url = try XCTUnwrap(URL(string: entry.url + "/models"))
        let req = try XCTUnwrap(entry.modelsRequest(url: url, key: "k"))
        XCTAssertEqual(req.value(forHTTPHeaderField: "x-api-key"), "k")
        XCTAssertEqual(req.value(forHTTPHeaderField: "anthropic-version"), "2023-06-01")
        XCTAssertNil(req.value(forHTTPHeaderField: "Authorization"))
        let legacy = try XCTUnwrap(ProviderEntry().modelsRequest(url: url, key: "k"))
        XCTAssertEqual(legacy.value(forHTTPHeaderField: "Authorization"), "Bearer k")
        XCTAssertNil(legacy.value(forHTTPHeaderField: "x-api-key"))
        let saved = try ProvidersFile.encode([entry])
        let rows = try XCTUnwrap(JSONSerialization.jsonObject(with: saved) as? [[String: Any]])
        XCTAssertEqual(rows.first?["protocol"] as? String, "anthropic")
    }

    func testAnthropicRedirectDelegateRefusesEveryRedirect() async throws {
        let delegate = ProviderNoRedirect()
        XCTAssertTrue(delegate.responds(to: NSSelectorFromString("URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:")))
        let url = try XCTUnwrap(URL(string: "https://example.org/models"))
        let task = URLSession.shared.dataTask(with: url)
        let target = URLRequest(url: try XCTUnwrap(URL(string: "https://example.net/models")))
        for status in [301, 302, 307, 308] {
            let response = try XCTUnwrap(HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil))
            let result = await delegate.urlSession(.shared, task: task, willPerformHTTPRedirection: response, newRequest: target)
            XCTAssertNil(result)
        }
    }

    func testInvalidProtocolDoesNotHideOrRewriteOtherProviders() throws {
        for raw in ["123", "null", #""Anthropic""#] {
            let data = Data("""
            [{"name":"oa","url":"https://example.org"},{"name":"bad","url":"https://example.net","protocol":\(raw)}]
            """.utf8)
            let rows = ProvidersFile.decode(data)
            XCTAssertEqual(rows.map(\.name), ["oa", "bad"])
            var bad = try XCTUnwrap(rows.last)
            XCTAssertNotNil(bad.problem())
            let url = try XCTUnwrap(URL(string: bad.url))
            let request: URLRequest? = bad.modelsRequest(url: url, key: "dummy")
            XCTAssertNil(request)
            let back = try JSONDecoder().decode([JSONValue].self, from: ProvidersFile.encode(rows))
            XCTAssertEqual(back, try JSONDecoder().decode([JSONValue].self, from: data))
            bad.apiProtocol = "anthropic"
            XCTAssertNil(bad.problem())
        }
    }

    func testMalformedRowDoesNotHideValidProvidersOrAllowDestructiveSave() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let data = Data(#"{"providers":[{"name":"oa","url":"https://example.org"},{"models":42}]}"#.utf8)
        try data.write(to: file)
        XCTAssertEqual(ProvidersFile.load(path: file.path).map(\.name), ["oa"])
        XCTAssertThrowsError(try ProvidersFile.save([], path: file.path))
        XCTAssertEqual(try Data(contentsOf: file), data)
    }

    func testAutomaticPromptCachingIsOptIn() throws {
        var entry = ProviderEntry(name: "a", url: "https://example.org")
        entry.apiProtocol = "anthropic"
        XCTAssertFalse(entry.promptCaching)
        entry.promptCaching = true
        let data = try ProvidersFile.encode([entry])
        XCTAssertTrue(try XCTUnwrap(ProvidersFile.decode(data).first).promptCaching)
        entry.apiProtocol = "openai"
        XCTAssertFalse(entry.promptCaching)
    }

    func testSaveProtectsUnreadableProviders() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let original = Data("[{".utf8)
        try original.write(to: file)
        XCTAssertThrowsError(try ProvidersFile.save([], path: file.path))
        XCTAssertEqual(try Data(contentsOf: file), original)
    }

    func testFileRoundTripsInTheServersKeys() throws {
        let entries = [
            ProviderEntry(name: "openai", url: "https://api.openai.com/v1", apiKeyEnv: "OPENAI_API_KEY"),
            ProviderEntry(name: "box", url: "http://192.168.1.20:8080/v1", apiKey: "k", enabled: false, models: ["llama", "phi"]),
        ]
        let data = try ProvidersFile.encode(entries)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertTrue(text.contains("\"api_key_env\" : \"OPENAI_API_KEY\""))
        XCTAssertTrue(text.contains("\"enabled\" : false"))
        XCTAssertFalse(text.contains("\"api_key\" : \"\""), "empty keys are omitted, not written as empty strings")
        XCTAssertTrue(text.contains("https://api.openai.com/v1"), "slashes are not escaped")
        let back = ProvidersFile.decode(data)
        XCTAssertEqual(back.map(\.name), ["openai", "box"])
        XCTAssertEqual(back[1].models, ["llama", "phi"])
        XCTAssertFalse(back[1].enabled)
        XCTAssertTrue(back[0].enabled, "absent enabled reads as true")
    }

    /// The app writes providers.json whole, so a key it does not model — one the
    /// server gained, or a note the user left — must survive an edit-and-save.
    func testKeysTheAppDoesNotModelSurviveASave() throws {
        let tmp = NSTemporaryDirectory().appending("providers-extra-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(atPath: tmp) }
        let source = #"""
        [{"name":"local","url":"http://127.0.0.1:1234/v1","timeout_seconds":30,"notes":"hand-written"}]
        """#
        try source.data(using: .utf8)!.write(to: URL(fileURLWithPath: tmp))

        let entries = ProvidersFile.load(path: tmp)
        try ProvidersFile.save(entries, path: tmp)

        let data = try Data(contentsOf: URL(fileURLWithPath: tmp))
        let raw = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        XCTAssertEqual(raw.first?["name"] as? String, "local")
        XCTAssertEqual(raw.first?["timeout_seconds"] as? Int, 30)
        XCTAssertEqual(raw.first?["notes"] as? String, "hand-written")
    }

    func testDecodeAcceptsTheWrapperFormAndToleratesMissingKeys() {
        let wrapped = Data("{\"providers\":[{\"name\":\"a\",\"url\":\"http://a/v1\"}]}".utf8)
        XCTAssertEqual(ProvidersFile.decode(wrapped).map(\.name), ["a"])
        XCTAssertEqual(ProvidersFile.decode(Data("garbage".utf8)), [])
    }

    func testProblemMirrorsTheServersSkipRules() {
        XCTAssertNil(ProviderEntry(name: "open-ai_2.x", url: "https://x/v1").problem())
        XCTAssertNotNil(ProviderEntry(name: "", url: "https://x/v1").problem())
        XCTAssertNotNil(ProviderEntry(name: "bad name", url: "https://x/v1").problem())
        XCTAssertNotNil(ProviderEntry(name: "a@b", url: "https://x/v1").problem(), "@ is the routing delimiter")
        XCTAssertNotNil(ProviderEntry(name: "ok", url: "ftp://x/v1").problem())
        XCTAssertNotNil(ProviderEntry(name: "ok", url: "").problem())
        // Our own server is refused; another mlx-serve on a different port is fine.
        XCTAssertNotNil(ProviderEntry(name: "me", url: "http://localhost:11234").problem(serverPort: 11234))
        XCTAssertNotNil(ProviderEntry(name: "me", url: "http://127.0.0.1:11234/v1").problem(serverPort: 11234))
        XCTAssertNil(ProviderEntry(name: "other", url: "http://localhost:11235/v1").problem(serverPort: 11234))
        XCTAssertNil(ProviderEntry(name: "lan", url: "http://192.168.1.20:11234/v1").problem(serverPort: 11234))
        XCTAssertEqual(ProvidersFile.duplicateNames([
            ProviderEntry(name: "a", url: "http://a/v1"), ProviderEntry(name: "a", url: "http://b/v1"), ProviderEntry(name: "c", url: "http://c/v1"),
        ]), ["a"])
        XCTAssertEqual(ProviderEntry.parseModelList("gpt-5, gpt-5-mini\n\n o3 "), ["gpt-5", "gpt-5-mini", "o3"])
    }

    func testStatusDecodes() {
        let data = Data("{\"providers\":[{\"name\":\"openai\",\"url\":\"https://x/v1\",\"up\":true,\"probed\":true,\"models\":12}]}".utf8)
        XCTAssertEqual(ProviderStatus.decodeList(data), [ProviderStatus(name: "openai", url: "https://x/v1", up: true, probed: true, models: 12)])
    }

    /// A provider row is remote like a LAN row (same `<id>@<host>` routing, no
    /// local residency) but lists under its own heading.
    @MainActor
    func testProviderRowsAreRemoteAndGroupUnderProviders() {
        let info = APIClient.parseModelInfo([
            "id": "gpt-5@openai", "provider": "openai", "capabilities": ["chat"], "loaded": true,
        ])
        // The tray's In Memory list is what THIS Mac holds: 431 provider rows
        // once listed there, each with an eject button that could do nothing.
        let sm = ServerManager()
        sm.allModels = [info, APIClient.parseModelInfo(["id": "gemma@Studio", "lan_peer": "Studio", "loaded": true]),
                        APIClient.parseModelInfo(["id": "local", "loaded": true]), APIClient.parseModelInfo(["id": "stub", "loaded": false])]
        XCTAssertEqual(sm.residentModels.map(\.name), ["local"])
        XCTAssertEqual(info.provider, "openai")
        XCTAssertEqual(info.lanPeer, "openai", "routing surfaces treat it as a remote host")
        XCTAssertTrue(info.lanAdvertises("chat"))
        XCTAssertEqual(info.lanDisplayName, "gpt-5 · openai")

        let lan = APIClient.parseModelInfo(["id": "gemma@Studio", "lan_peer": "Studio", "capabilities": ["chat"]])
        XCTAssertNil(lan.provider)
        XCTAssertEqual(ModelPalette.remoteSection(for: lan), ModelPalette.networkSection)
        XCTAssertEqual(ModelPalette.remoteSection(for: info), ModelPalette.providersSection)
        let rows = ModelPalette.rows(local: [], lan: [lan, info])
        XCTAssertEqual(rows.first { $0.tag.hasSuffix("gpt-5@openai") }?.section, ModelPalette.providersSection)
        XCTAssertEqual(rows.first { $0.tag.hasSuffix("gemma@Studio") }?.section, ModelPalette.networkSection)
    }

    func testModelPickerReadsTheProvidersOwnList() {
        let body = Data(#"{"data":[{"id":"gpt-5"},{"id":""},{"object":"model"},{"id":"o3"}]}"#.utf8)
        XCTAssertEqual(ProviderEntry.modelIds(fromModelsBody: body), ["gpt-5", "o3"])
        XCTAssertNil(ProviderEntry.modelIds(fromModelsBody: Data("<html>".utf8)))
        XCTAssertEqual(ProviderEntry.modelsURLs(for: "https://openrouter.ai/api/v1/").map(\.absoluteString),
                       ["https://openrouter.ai/api/v1/models"])
        XCTAssertEqual(ProviderEntry.modelsURLs(for: "http://box:1234").map(\.absoluteString),
                       ["http://box:1234/models", "http://box:1234/v1/models"])
    }
}

final class SettingsFormStateProviderTests: XCTestCase {
    /// Delete removes exactly the named row and its field text, whichever row it is.
    func testRemovingAProviderKeepsTheOthersAndTheirText() {
        let form = SettingsFormState()
        let rows = ["a", "b", "c"].map { name -> ProviderEntry in
            var e = ProviderEntry()
            e.name = name
            return e
        }
        form.providerEntries = rows
        for row in rows { form.providerModelText[row.id] = row.name }

        form.removeProvider(id: rows[2].id) // the last row: its index is gone after the removal
        XCTAssertEqual(form.providerEntries.map(\.name), ["a", "b"])
        form.removeProvider(id: rows[0].id)
        XCTAssertEqual(form.providerEntries.map(\.name), ["b"])
        XCTAssertEqual(form.providerModelText, [rows[1].id: "b"])
    }

    /// A provider that does not answer says why (#1088): "Unreachable" alone read like a bad key.
    func testAnUnreachableProviderSaysWhy() {
        func row(_ down: String?) -> ProviderStatus {
            var extra = ""
            if let down { extra = ",\"down\":\"\(down)\"" }
            let json = "{\"providers\":[{\"name\":\"shim\",\"url\":\"http://127.0.0.1:8080/v1\",\"up\":false,\"probed\":true,\"models\":0\(extra)}]}"
            return ProviderStatus.decodeList(Data(json.utf8))[0]
        }
        XCTAssertEqual(row("refused").line, "Unreachable — nothing is listening at 127.0.0.1:8080")
        XCTAssertEqual(row("dns").line, "Unreachable — 127.0.0.1 does not resolve")
        XCTAssertEqual(row("timeout").line, "Unreachable — no answer from 127.0.0.1:8080 in time")
        XCTAssertEqual(row("tls").line, "Unreachable — the secure connection to 127.0.0.1:8080 failed")
        XCTAssertEqual(row(nil).line, "Unreachable", "an older server sends no reason")
        XCTAssertEqual(row("other").line, "Unreachable")
    }
}
