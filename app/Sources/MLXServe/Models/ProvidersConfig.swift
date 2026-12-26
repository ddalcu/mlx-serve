import Foundation

/// The server handles discovery and routing for entries in providers.json.
struct ProviderEntry: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String = ""
    var url: String = ""
    // Preserve unknown values until the user explicitly picks a protocol.
    private var storedProtocol: JSONValue = .string("openai")
    var apiProtocol: String {
        get {
            if case .string(let value) = storedProtocol { return value }
            return ""
        }
        set { storedProtocol = .string(newValue) }
    }
    var hasKnownProtocol: Bool { apiProtocol == "openai" || apiProtocol == "anthropic" }
    var promptCaching: Bool {
        get { apiProtocol == "anthropic" && extra["prompt_caching"] == .bool(true) }
        set { extra["prompt_caching"] = newValue ? .bool(true) : nil }
    }
    var apiKey: String = ""
    /// Env var read by the server; wins over `apiKey` when set and non-empty.
    var apiKeyEnv: String = ""
    var enabled: Bool = true
    /// Model ids to expose. Filters the provider's own `/v1/models` list;
    /// the whole list for a provider that has none. Empty = everything.
    var models: [String] = []
    /// Keys the server reads or a hand-edit added that this build does not model.
    var extra: [String: JSONValue] = [:]

    enum CodingKeys: String, CodingKey, CaseIterable {
        case name, url, enabled, models
        case apiProtocol = "protocol"
        case apiKey = "api_key"
        case apiKeyEnv = "api_key_env"
    }

    init() {}

    init(name: String, url: String, apiKey: String = "", apiKeyEnv: String = "", enabled: Bool = true, models: [String] = []) {
        self.name = name
        self.url = url
        self.apiKey = apiKey
        self.apiKeyEnv = apiKeyEnv
        self.enabled = enabled
        self.models = models
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        url = try c.decodeIfPresent(String.self, forKey: .url) ?? ""
        if c.contains(.apiProtocol) { storedProtocol = try c.decode(JSONValue.self, forKey: .apiProtocol) }
        apiKey = try c.decodeIfPresent(String.self, forKey: .apiKey) ?? ""
        apiKeyEnv = try c.decodeIfPresent(String.self, forKey: .apiKeyEnv) ?? ""
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        models = try c.decodeIfPresent([String].self, forKey: .models) ?? []
        extra = try decoder.container(keyedBy: DynamicCodingKey.self)
            .unmodelled(known: Set(CodingKeys.allCases.map(\.stringValue)))
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name)
        try c.encode(url, forKey: .url)
        if apiProtocol != "openai" { try c.encode(storedProtocol, forKey: .apiProtocol) }
        if !apiKey.isEmpty { try c.encode(apiKey, forKey: .apiKey) }
        if !apiKeyEnv.isEmpty { try c.encode(apiKeyEnv, forKey: .apiKeyEnv) }
        if !enabled { try c.encode(enabled, forKey: .enabled) }
        if !models.isEmpty { try c.encode(models, forKey: .models) }
        var dynamic = encoder.container(keyedBy: DynamicCodingKey.self)
        try dynamic.encodeUnmodelled(extra, known: Set(CodingKeys.allCases.map(\.stringValue)))
    }

    /// Why the server would skip this row, or nil. Mirrors `providers.zig`'s
    /// `parseConfigs` so the editor refuses exactly what the server refuses.
    /// `serverPort` is the port MLX Core's own server listens on: adding that
    /// server as its own provider makes every proxied request land back on it.
    func problem(serverPort: UInt16? = nil) -> String? {
        if !hasKnownProtocol { return "Unknown provider protocol" }
        if name.isEmpty { return "Name is required" }
        if name.count > 64 { return "Name is too long" }
        if !name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) {
            return "Name may only use letters, digits, - _ ."
        }
        let u = url.trimmingCharacters(in: .whitespaces)
        if !(u.hasPrefix("http://") || u.hasPrefix("https://")) { return "URL must start with http:// or https://" }
        if let serverPort, Self.isLoopback(url: u, port: serverPort) {
            return "That is the server MLX-Serve is running — add an mlx-serve on a different port"
        }
        return nil
    }

    /// Mirrors `providers.zig`'s `isSelfUrl`: loopback host + the given port.
    static func isLoopback(url: String, port: UInt16) -> Bool {
        guard let parsed = URL(string: url), let host = parsed.host, parsed.port == Int(port) else { return false }
        return host == "localhost" || host == "::1" || host == "0.0.0.0" || host.hasPrefix("127.")
    }

    func modelsRequest(url: URL, key: String) -> URLRequest? {
        guard hasKnownProtocol else { return nil }
        var request = URLRequest(url: url, timeoutInterval: 15)
        if apiProtocol == "anthropic" {
            request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            if !key.isEmpty { request.setValue(key, forHTTPHeaderField: "x-api-key") }
        } else if !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    /// Both protocols list model IDs under data[].id.
    static func modelIds(fromModelsBody data: Data) -> [String]? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = obj["data"] as? [[String: Any]] else { return nil }
        return list.compactMap { ($0["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } }
    }

    /// `<url>/models` URLs to try, in order: the URL as written, then the
    /// `/v1` sibling the server also probes for a bare `host:port`.
    static func modelsURLs(for base: String) -> [URL] {
        var b = base.trimmingCharacters(in: .whitespaces)
        while b.hasSuffix("/") { b.removeLast() }
        var candidates = [b + "/models"]
        if !b.hasSuffix("/v1") { candidates.append(b + "/v1/models") }
        return candidates.compactMap(URL.init(string:))
    }

    /// Model ids typed one per line or comma-separated.
    static func parseModelList(_ text: String) -> [String] {
        text.split(whereSeparator: { $0 == "\n" || $0 == "," })
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }
}

enum ProvidersFile {
    static let defaultPath = NSString(string: "~/.mlx-serve/providers.json").expandingTildeInPath

    /// Missing file = no providers. Accepts the bare-array form the app writes
    /// and the `{"providers":[...]}` wrapper the server also reads.
    static func load(path: String = defaultPath) -> [ProviderEntry] {
        guard let data = FileManager.default.contents(atPath: path) else { return [] }
        return decode(data)
    }

    static func decode(_ data: Data) -> [ProviderEntry] {
        // Isolate malformed entries on read, but validate the whole file before writing.
        struct Row: Decodable {
            let entry: ProviderEntry?
            init(from decoder: Decoder) throws { entry = try? ProviderEntry(from: decoder) }
        }
        struct Wrapper: Decodable { let providers: [Row] }
        let dec = JSONDecoder()
        let rows = (try? dec.decode([Row].self, from: data))
            ?? (try? dec.decode(Wrapper.self, from: data))?.providers
        return rows?.compactMap(\.entry) ?? []
    }

    private static func checkedDecode(_ data: Data) throws -> [ProviderEntry] {
        let dec = JSONDecoder()
        if let list = try? dec.decode([ProviderEntry].self, from: data) { return list }
        struct Wrapper: Decodable { let providers: [ProviderEntry] }
        return try dec.decode(Wrapper.self, from: data).providers
    }

    static func encode(_ entries: [ProviderEntry]) throws -> Data {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try enc.encode(entries)
    }

    static func save(_ entries: [ProviderEntry], path: String = defaultPath) throws {
        // A failed load presents an empty list. Autosave must leave the original file intact.
        if FileManager.default.fileExists(atPath: path) {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            if !data.isEmpty { _ = try checkedDecode(data) }
        }
        let dir = (path as NSString).deletingLastPathComponent
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try encode(entries).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Names used twice — the server keeps the first and skips the rest.
    static func duplicateNames(_ entries: [ProviderEntry]) -> Set<String> {
        var seen: Set<String> = []
        var dups: Set<String> = []
        for e in entries where !seen.insert(e.name).inserted { dups.insert(e.name) }
        return dups
    }
}

/// One row of `GET /v1/providers` — the server's live view of a provider.
struct ProviderStatus: Decodable, Equatable {
    var name: String
    var url: String
    var up: Bool
    var probed: Bool
    var models: Int
    /// Why a probed provider gave no answer (`refused`, `dns`, `timeout`, `tls`, `other`); absent from older servers.
    var down: String? = nil

    /// The row's status line. A provider that does not answer says why: "Unreachable" alone read like a bad key.
    var line: String {
        if !probed { return "Checking…" }
        if up { return "Up — \(models) model\(models == 1 ? "" : "s")" }
        let parts = URL(string: url)
        let host = parts?.host ?? url
        let hostPort = parts?.port.map { "\(host):\($0)" } ?? host
        switch down {
        case "refused": return L10n.format("Unreachable — nothing is listening at %@", hostPort)
        case "dns": return L10n.format("Unreachable — %@ does not resolve", host)
        case "timeout": return L10n.format("Unreachable — no answer from %@ in time", hostPort)
        case "tls": return L10n.format("Unreachable — the secure connection to %@ failed", hostPort)
        default: return "Unreachable"
        }
    }

    static func decodeList(_ data: Data) -> [ProviderStatus] {
        struct Wrapper: Decodable { let providers: [ProviderStatus] }
        return (try? JSONDecoder().decode(Wrapper.self, from: data))?.providers ?? []
    }
}
