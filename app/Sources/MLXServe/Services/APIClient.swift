import Foundation

struct TokenUsage {
    let promptTokens: Int
    let completionTokens: Int
    let totalTokens: Int
    let tokensPerSecond: Double
}

enum SSEEvent {
    case content(String)
    case reasoning(String)
    case usage(TokenUsage)
    case toolCalls([APIClient.ToolCall])
    /// The reply was CUT — `finish_reason: "length"`, whose cause comes from
    /// the server's sibling `finish_details` (a max_tokens cap and a
    /// degenerate-tail loop cut share the one OpenAI value).
    case truncated(TruncationNotice.Cause)
    /// The reply broke off: a server error frame (its text also arrives as
    /// `.content`) or a stream that stopped with no end signal.
    case serverError(String)
    case done
}

/// Surfacing real HTTP errors instead of the cryptic NSURLErrorDomain -1011. The body snippet is
/// truncated server output (typically a JSON error from mlx-serve, e.g. "Prompt too long").
enum APIError: LocalizedError {
    case badStatus(code: Int, detail: String, errorType: String? = nil)

    var errorDescription: String? {
        switch self {
        case .badStatus(let code, let detail, _):
            // Friendly message for the most common failure: combined system prompt + tools blew past the
            // model's context window. Tool-heavy MCP servers can do this on their own.
            if Self.looksLikeContextOverflow(detail) {
                return """
                Your prompt + tool definitions are larger than the model's context window. Try one of:
                  • Increase context size: menu bar → Settings → bump Context (needs more RAM)
                  • Use a model with a larger context window
                  • Disable some MCP servers (gear icon on the MCP pill) or turn Tools off
                """
            }
            if detail.isEmpty {
                return "HTTP \(code) from mlx-serve. Check the server log (menu bar → log icon)."
            }
            return "HTTP \(code) from mlx-serve: \(detail)"
        }
    }

    /// The server's error bodies are `{"error":{"message":"…"}}`, and its
    /// named 400s exist to tell the user what to do — extract the message,
    /// degrade to a trimmed snippet for foreign bodies, and never return
    /// empty (an empty detail renders as a bare status code).
    static func errorDetail(fromBody data: Data) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let err = obj["error"] as? [String: Any],
           let msg = err["message"] as? String, !msg.isEmpty {
            return msg
        }
        let s = String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return s.isEmpty ? "stream start failed" : String(s.prefix(300))
    }

    static func errorType(fromBody data: Data) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let err = obj["error"] as? [String: Any] else { return nil }
        if let type = err["type"] as? String, !type.isEmpty { return type }
        if let code = err["code"] as? String, !code.isEmpty { return code }
        return nil
    }

    static func fromHTTP(code: Int, body data: Data) -> APIError {
        .badStatus(code: code, detail: errorDetail(fromBody: data), errorType: errorType(fromBody: data))
    }

    private static func looksLikeContextOverflow(_ detail: String) -> Bool {
        let lower = detail.lowercased()
        return lower.contains("exceeds maximum context length")
            || lower.contains("context length exceeded")
            || lower.contains("prompt too long")
            || lower.contains("maximum context")
    }
}

struct RetryPolicy {
    let maxRetries: Int
    let baseDelayMs: Int
    let maxDelayMs: Int

    static let `default` = RetryPolicy(maxRetries: 5, baseDelayMs: 500, maxDelayMs: 16_000)
    static let aggressive = RetryPolicy(maxRetries: 3, baseDelayMs: 200, maxDelayMs: 4_000)

    func delay(for attempt: Int) -> UInt64 {
        let base = min(baseDelayMs * Int(pow(2.0, Double(attempt - 1))), maxDelayMs)
        let jitter = Int.random(in: 0..<max(1, base / 4))
        return UInt64(base + jitter) * 1_000_000  // nanoseconds
    }
}

class APIClient {
    /// Host used to reach the server. Set to `ServerOptions.host` at launch so
    /// a server bound to a specific interface address is still reachable;
    /// wide binds stay on loopback (the no-api-key trust boundary).
    var host: String = "127.0.0.1"
    /// The `--api-key` the app launched its server with. Every request to that server carries it, so
    /// `--api-key-strict` (and a bind to one interface, reached off loopback) still answers the app.
    static var localKey: String {
        get { keyLock.lock(); defer { keyLock.unlock() }; return launchKey }
        set { keyLock.lock(); launchKey = newValue; keyLock.unlock() }
    }
    nonisolated(unsafe) private static var launchKey = ""
    private static let keyLock = NSLock()

    /// The key a coding agent the app launches sends: the launch key, else a placeholder loopback ignores.
    static var agentKey: String { localKey.isEmpty ? "mlx-serve" : localKey }

    /// A request to this app's server, carrying `localKey` when one is set.
    static func request(_ url: URL) -> URLRequest {
        var r = URLRequest(url: url)
        if !localKey.isEmpty { r.setValue("Bearer \(localKey)", forHTTPHeaderField: "Authorization") }
        return r
    }

    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 600
        config.timeoutIntervalForResource = 3600
        config.waitsForConnectivity = true
        return URLSession(configuration: config)
    }()
    /// For a poll that has to fail at once on a server that is not listening yet: a request on `session`, which waits
    /// for connectivity, stays pending on a closed port and does not recover when the server comes up.
    private let pollSession = URLSession(configuration: .ephemeral)
    private let decoder = JSONDecoder()

    /// Tokenizes text with the active local tokenizer. This excludes the chat
    /// template, so callers also reserve envelope/tool overhead and headroom.
    func contextTokenCount(port: UInt16, text: String) async throws -> Int {
        var request = URLRequest(url: serverURL(port: port, path: "/tokenize"))
        request.httpMethod = "POST"
        request.timeoutInterval = 60
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("close", forHTTPHeaderField: "Connection")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["content": text])
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw APIError.badStatus(code: (response as? HTTPURLResponse)?.statusCode ?? 0,
                                     detail: APIError.errorDetail(fromBody: data))
        }
        struct Tokens: Decodable { let tokens: [Int] }
        return try JSONDecoder().decode(Tokens.self, from: data).tokens.count
    }

    /// Build a URL pointing at the server, honouring `host`. The settings
    /// field is free text, so anything that does not form a valid URL falls
    /// back to loopback instead of trapping — a 1 s health poll must be able
    /// to report the server down, not crash the app.
    func serverURL(port: UInt16, path: String) -> URL {
        var effectiveHost = host
        if effectiveHost.isEmpty || effectiveHost == "0.0.0.0" || effectiveHost == "::" {
            effectiveHost = "127.0.0.1"
        }
        if effectiveHost.hasPrefix("[") && effectiveHost.hasSuffix("]") {
            effectiveHost = String(effectiveHost.dropFirst().dropLast())
        }
        let authority = effectiveHost.contains(":") ? "[\(effectiveHost)]" : effectiveHost
        return URL(string: "http://\(authority):\(port)\(path)")
            ?? URL(string: "http://127.0.0.1:\(port)\(path)")!
    }

    func checkHealth(port: UInt16) async throws -> Bool {
        let url = serverURL(port: port, path: "/health")
        let (data, response) = try await session.data(for: APIClient.request(url))
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            return false
        }
        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let status = json["status"] as? String {
            return status == "ok"
        }
        return false
    }

    func fetchModels(port: UInt16) async throws -> ModelInfo? {
        // Backwards-compat single-model accessor. Returns the first entry
        // (the server sorts the default model to index 0).
        let all = try await fetchAllModels(port: port)
        return all.first
    }

    /// Plan 05 Phase G — fetch every entry the registry knows about. New
    /// callers prefer this over `fetchModels(port:)` so the picker UI can
    /// show loaded/unloaded badges per model.
    func fetchAllModels(port: UInt16) async throws -> [ModelInfo] {
        try await fetchModelList(port: port).models
    }

    /// `/v1/models` whole: the rows, the LAN peers that refused us for want of a key, and
    /// every peer's address.
    func fetchModelList(port: UInt16) async throws -> (models: [ModelInfo], lanNeedsKey: [String], lanPeers: [String: LanPeer]) {
        let (data, _) = try await session.data(for: APIClient.request(serverURL(port: port, path: "/v1/models")))
        return Self.parseModelsBody(data)
    }

    static func parseModelsBody(_ data: Data) -> (models: [ModelInfo], lanNeedsKey: [String], lanPeers: [String: LanPeer]) {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let dataArr = json["data"] as? [[String: Any]] else { return ([], [], [:]) }
        var peers: [String: LanPeer] = [:]
        for p in json["lan_peers"] as? [[String: Any]] ?? [] {
            guard let name = p["name"] as? String else { continue }
            peers[name] = LanPeer(kind: MachineKind(os: p["os"] as? String ?? "", model: p["model"] as? String ?? ""),
                                  leads: p["leads"] as? String ?? "", joined: p["joined"] as? Bool ?? false,
                                  url: (p["url"] as? String).flatMap(URL.init(string:)),
                                  freeBytes: Int64(p["free_mib"] as? Int ?? 0) << 20)
        }
        let rows = dataArr.map { parseModelInfo($0) }
        let local = Set(rows.filter { $0.lanPeer == nil }.map(\.name))
        let models = rows.compactMap { row -> ModelInfo? in
            guard row.lanPeer == nil else { return row }
            if row.name.hasSuffix("+glp"), local.contains(String(row.name.dropLast(4))) { return nil }
            var model = row
            let alias = row.name + "+glp"
            if local.contains(alias) { model.glpID = alias }
            return model
        }
        return (models, json["lan_needs_key"] as? [String] ?? [], peers)
    }

    // Internal (not private) so unit tests can exercise the capability/meta
    // parsing directly via `@testable import`.
    static func parseModelInfo(_ first: [String: Any]) -> ModelInfo {
        let name = first["id"] as? String ?? "unknown"
        let meta = first["meta"] as? [String: Any] ?? [:]
        // Pre-Phase-G servers omit `state`/`loaded`/`bytes_resident` at the
        // top level. Default to `loaded=true` so existing single-model
        // behavior continues unchanged when a new app talks to an old server.
        // A peer can advertise a model without reporting residency.
        let topLoaded = first["loaded"] as? Bool ?? (first["lan_peer"] == nil)
        let topState = first["state"] as? String
        let topBytesResident = first["bytes_resident"] as? UInt64 ?? 0
        let topBytesOnDisk: UInt64? = {
            if let v = first["bytes_on_disk"] as? UInt64 { return v }
            if let v = meta["bytes_on_disk"] as? UInt64 { return v }
            return nil
        }()
        // Audio support is advertised at the top level of the model object
        // (capabilities / input_modalities), not under `meta`.
        let caps = first["capabilities"] as? [String] ?? []
        let mods = first["input_modalities"] as? [String] ?? []
        let supportsAudio = caps.contains("audio") || mods.contains("audio")
        // Vision is advertised the same way; it drops out automatically when the
        // server runs with `--no-vision` (the encoder isn't loaded), so this is
        // the live "can this model see images right now?" signal.
        let supportsVision = caps.contains("vision") || mods.contains("image")
        // Video rides input_modalities only (no separate "video" capability —
        // that string is already claimed by media-GENERATION models); it can
        // never be true without supportsVision, since video piggybacks the
        // same vision tower server-side.
        let supportsVideo = supportsVision && mods.contains("video")
        // A model that answers in speech itself (LFM3-Audio / Omni): its own voice replaces dictation + TTS.
        let speaks = (first["output_modalities"] as? [String] ?? []).contains("audio")
        // Encoder-only entries advertise "embeddings" even as unloaded stubs
        // (the server peeks model_type at discovery); architecture is the
        // belt-and-suspenders signal for loaded entries.
        let yarn = meta["yarn"] as? [String: Any]
        var yarnJSON: String?
        if let ov = yarn?["overrides"] as? [String: Any],
           let data = try? JSONSerialization.data(withJSONObject: ov, options: [.sortedKeys]) {
            yarnJSON = String(data: data, encoding: .utf8)
        }
        let supportsEmbeddings = caps.contains("embeddings")
            || (meta["architecture"] as? String) == "bert"
        return ModelInfo(
            name: name,
            quantBits: meta["quantization_bits"] as? Int ?? 0,
            layers: meta["num_layers"] as? Int ?? 0,
            hiddenSize: meta["hidden_size"] as? Int ?? 0,
            vocabSize: meta["vocab_size"] as? Int ?? 0,
            contextLength: meta["context_length"] as? Int ?? 0,
            modelMaxTokens: meta["model_max_tokens"] as? Int ?? 0,
            yarnOverrides: yarnJSON,
            yarnWindow: yarn?["window"] as? Int ?? 0,
            architecture: meta["architecture"] as? String ?? "",
            engineName: meta["engine"] as? String ?? "",
            isMoE: meta["is_moe"] as? Bool ?? false,
            supportsAudio: supportsAudio,
            supportsVision: supportsVision,
            supportsVideo: supportsVideo,
            supportsEmbeddings: supportsEmbeddings,
            speaks: speaks,
            voices: first["voices"] as? [String] ?? [],
            capabilities: caps,
            drafterLoaded: meta["drafter_loaded"] as? Bool ?? false,
            drafterPath: meta["drafter_path"] as? String,
            drafterStone: (meta["drafter_path"] as? String).flatMap { DrafterGems.readConfig($0) }.flatMap { DrafterGems.stone(drafterConfig: $0) },
            mtpLoaded: meta["mtp_loaded"] as? Bool ?? false,
            qwen4Prefill: (meta["qwen4_w8a8"] as? String).flatMap(Qwen4Prefill.init(rawValue:)),
            mtpAvailable: meta["mtp_available"] as? Bool,
            specExact: meta["spec_exact"] as? Bool,
            kvQuant: meta["kv_quant"] as? String ?? "",
            loaded: topLoaded,
            state: topState,
            bytesResident: topBytesResident,
            bytesOnDisk: topBytesOnDisk,
            // Model-author sampling recommendations from generation_config.json.
            // Emitted as JSON `null` (→ NSNull → nil) when absent, or the keys
            // are missing entirely on a pre-this-feature server.
            recTemperature: meta["gen_temperature"] as? Double,
            recTopP: meta["gen_top_p"] as? Double,
            recTopK: meta["gen_top_k"] as? Int,
            lanPeer: (first["lan_peer"] as? String) ?? (first["provider"] as? String),
            provider: first["provider"] as? String,
            agentBudget: AgentBudget.parse(first["agent_budget"]),
            modality: first["modality"] as? String,
            engines: first["engines"] as? [String] ?? [],
            expertBank: ExpertBank.parse(first["stream_experts"]),
            splashDraft: SplashDraftOffer.parse(first["splash_draft"])
        )
    }

    /// Plan 05 Phase G — POST /v1/load-model. Returns the resulting
    /// `ModelInfo` after the load completes (blocks for seconds on a cold
    /// load). Throws if the id is unknown (404) or load fails (500).
    /// The /v1/load-model request body. `setDefault` rides only on a model
    /// SWITCH: it re-points the server's default (requests that omit `model`,
    /// the "mlx-serve" alias, /v1/models' default-first sort). A media-gen
    /// side-load must NOT carry it — it loads BESIDE the chat model, and
    /// stealing the default would re-route every aliased chat request to a
    /// model that 400s them.
    static func loadModelBody(id: String, setDefault: Bool) -> [String: Any] {
        var body: [String: Any] = ["model": id]
        if setDefault { body["default"] = true }
        return body
    }

    func loadModel(port: UInt16, id: String, setDefault: Bool = false) async throws -> ModelInfo {
        let url = serverURL(port: port, path: "/v1/load-model")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        // Load can take 10–60 s on a fresh model; raise above the default.
        request.timeoutInterval = 180
        let body = Self.loadModelBody(id: id, setDefault: setDefault)
        // withoutEscapingSlashes: `id` may be an absolute path (the
        // auto-downloaded encoder registers by path) — keep it readable in
        // logs. The server unescapes either form.
        request.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw APIError.fromHTTP(code: code, body: data)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let modelObj = json["model"] as? [String: Any] else {
            throw URLError(.cannotParseResponse)
        }
        return Self.parseModelInfo(modelObj)
    }

    /// POST /v1/unload-model — free a model's resident GPU state (the registry
    /// keeps the stub so it can reload). Used by the media-gen
    /// load→generate→unload flow. Idempotent server-side; a non-resident model
    /// returns 200.
    /// Ask the server to absorb models downloaded after it booted (discovery
    /// only walks the roots at startup). Add-only and idempotent server-side.
    func reloadProviders(port: UInt16) async throws {
        let url = serverURL(port: port, path: "/v1/providers/reload")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.timeoutInterval = 10
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw APIError.badStatus(code: (response as? HTTPURLResponse)?.statusCode ?? -1,
                                     detail: String(decoding: data, as: UTF8.self))
        }
    }

    func providerStatus(port: UInt16) async throws -> [ProviderStatus] {
        let url = serverURL(port: port, path: "/v1/providers")
        var request = APIClient.request(url)
        request.timeoutInterval = 10
        let (data, _) = try await session.data(for: request)
        return ProviderStatus.decodeList(data)
    }

    func rescanModels(port: UInt16) async throws {
        let url = serverURL(port: port, path: "/v1/models/rescan")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.timeoutInterval = 30
        let (_, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw APIError.badStatus(code: (response as? HTTPURLResponse)?.statusCode ?? -1, detail: "")
        }
    }

    /// `GET /v1/load-progress`: every model mid-load, by path.
    func loadProgress(port: UInt16) async throws -> [String: LoadProgress] {
        var request = APIClient.request(serverURL(port: port, path: "/v1/load-progress"))
        request.timeoutInterval = 5
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw APIError.badStatus(code: (response as? HTTPURLResponse)?.statusCode ?? -1, detail: "")
        }
        return LoadProgress.parse(data)
    }

    static func unloadModelBody(id: String, ifIdle: Bool = false) -> [String: Any] {
        var body: [String: Any] = ["model": id]
        if ifIdle { body["if_idle"] = true }
        return body
    }

    func unloadModel(port: UInt16, id: String, ifIdle: Bool = false) async throws {
        let url = serverURL(port: port, path: "/v1/unload-model")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 120
        let body = Self.unloadModelBody(id: id, ifIdle: ifIdle)
        request.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw APIError.fromHTTP(code: code, body: data)
        }
    }

    /// POST a media-generation endpoint with `stream:true` and yield each parsed
    /// SSE `data:` event as a dictionary (`{type:"progress"|"complete"|"error", …}`)
    /// against the MAIN server port. Replaces `NativeGenServer.postStream`. The
    /// connection is torn down when the consuming task is cancelled.
    nonisolated func streamGeneration(port: UInt16, path: String, json: [String: Any]) -> AsyncThrowingStream<[String: Any], Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var body = json
                    body["stream"] = true
                    var req = APIClient.request(serverURL(port: port, path: path))
                    req.httpMethod = "POST"
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    req.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])
                    // Byte-silence timeout, reset by every SSE byte. One H3
                    // denoise step at large sizes can be silent for ~50 min
                    // and the VAE decode tail sends nothing (#152/#157), so
                    // 900 killed the render mid-step. Stop still cancels:
                    // task cancel → socket close → server peerClosed abort.
                    req.timeoutInterval = 86_400
                    let (bytes, resp) = try await URLSession.shared.bytes(for: req)
                    let code = (resp as? HTTPURLResponse)?.statusCode ?? -1
                    guard code == 200 else {
                        // Read the error body: the server's named 400s say
                        // what to do, and throwing without them left the
                        // Failed card pointing at nothing.
                        var raw = Data()
                        for try await b in bytes {
                            raw.append(b)
                            if raw.count > 2048 { break }
                        }
                        throw APIError.fromHTTP(code: code, body: raw)
                    }
                    for try await line in bytes.sseLines {
                        guard line.hasPrefix("data: ") else { continue }
                        let payload = String(line.dropFirst(6))
                        if let d = payload.data(using: .utf8),
                           let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                            continuation.yield(obj)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// POST /v1/embeddings — batch-embed `input` with an encoder-only model
    /// (the server runs one padded masked GPU forward per 64-text chunk).
    /// Returns one vector per input, in input order.
    func embeddings(port: UInt16, model: String, input: [String]) async throws -> [[Double]] {
        let url = serverURL(port: port, path: "/v1/embeddings")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        // First call may cold-load the encoder model (seconds, not minutes).
        request.timeoutInterval = 120
        // withoutEscapingSlashes: a LAN model id's org prefix ("ddalcu/…@peer")
        // must not ship as `\/` — the server compares ids byte-wise.
        request.httpBody = try JSONSerialization.data(withJSONObject: ["model": model, "input": input], options: [.withoutEscapingSlashes])
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw APIError.fromHTTP(code: code, body: data)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = json["data"] as? [[String: Any]] else {
            throw URLError(.cannotParseResponse)
        }
        let ordered = rows.sorted { ($0["index"] as? Int ?? 0) < ($1["index"] as? Int ?? 0) }
        return ordered.compactMap { row in
            (row["embedding"] as? [Any])?.compactMap { ($0 as? NSNumber)?.doubleValue }
        }
    }

    struct PropsSnapshot {
        let memory: MemoryInfo
        /// nil when the server published no measured curve (the per-silicon
        /// tables applied), which the UI reads as "nothing to show".
        let specCost: SpecCostInfo?
        let batching: BatchingInfo?
        let cluster: ClusterInfo?
        /// Moves whenever `/v1/models` would read differently; nil from older servers.
        let registryGeneration: UInt64?
    }

    func fetchProps(port: UInt16) async throws -> PropsSnapshot? {
        let url = serverURL(port: port, path: "/props")
        let (data, _) = try await session.data(for: APIClient.request(url))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let mem = json["memory"] as? [String: Any] else { return nil }
        return PropsSnapshot(memory: MemoryInfo.parse(mem), specCost: SpecCostInfo.parse(json), batching: BatchingInfo.parse(json),
                             cluster: ClusterInfo.parse(json),
                             registryGeneration: (json["registry_generation"] as? NSNumber)?.uint64Value)
    }

    /// The whole `/props` document. Settings are per MODEL and the bare
    /// route answers for the default one, so a benchmark names the model it
    /// measures (with two chat models resident a row would otherwise record
    /// the other's KV quant); nil is the bare route, for discovering that
    /// default. Parsing lives in `BenchmarkSettings.flatten`; this hands
    /// back raw JSON.
    func fetchPropsRaw(port: UInt16, model: String? = nil) async throws -> [String: Any] {
        var components = URLComponents(url: serverURL(port: port, path: "/props"), resolvingAgainstBaseURL: false)
        components?.queryItems = model.map { [URLQueryItem(name: "model", value: $0)] }
        let url = components?.url ?? serverURL(port: port, path: "/props")
        let (data, _) = try await session.data(for: APIClient.request(url))
        return (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    /// Live throughput feed. 503s when the server was launched without
    /// `--metrics`, which reads as nil (the tray hides the rows).
    func fetchThroughput(port: UInt16) async throws -> ThroughputSnapshot? {
        let url = serverURL(port: port, path: "/metrics.json")
        let (data, response) = try await pollSession.data(for: APIClient.request(url))
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return ThroughputSnapshot.parse(json, at: Date().timeIntervalSinceReferenceDate)
    }

    // MARK: - Benchmarking

    /// The server's own measurement of one completion.
    ///
    /// A client cannot honestly time our stream: the SSE cadence is not the
    /// decode cadence (and with `tools` present the server buffers everything
    /// and flushes at the end, which is how the console once reported 937
    /// tok/s on a 2B). The `timings` block is measured around the forward
    /// passes, so it is the only defensible source for a published number.
    struct CompletionTimings {
        var promptTokens: Int
        var cachedTokens: Int
        var prefillMs: Double
        var prefillTps: Double
        var completionTokens: Int
        var decodeMs: Double
        var decodeTps: Double
        var tokenizeMs: Double
        var finishReason: String
        /// The answer text, only when the caller asked for it.
        var content: String

        /// Server-side time to first token.
        var ttftMs: Double { tokenizeMs + prefillMs }

        // NOTE: deliberately no `reusedCache` here. `cachedTokens > 0` looks
        // like the obvious test and is wrong — the chat-template header always
        // matches, so it is never zero and every run gets thrown away. The
        // judgement is benchmark methodology, not HTTP:
        // `BenchmarkPrompt.prefillWasReused`.
    }

    /// One non-streaming benchmark request. Sampling is pinned (temp 0, top_p 1,
    /// thinking off) so the workload is identical on every machine.
    func benchmarkCompletion(
        port: UInt16,
        model: String,
        prompt: String,
        maxTokens: Int,
        returnsContent: Bool = false,
        timeout: TimeInterval = 900
    ) async throws -> CompletionTimings {
        let url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        // A cold load on a large checkpoint is minutes, and a 128-token decode
        // on a 235B is not fast either.
        request.timeoutInterval = timeout

        let body: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": prompt]],
            "max_tokens": maxTokens,
            "temperature": 0,
            "top_p": 1,
            "stream": false,
            // Thinking would spend the token budget before any answer starts,
            // making the decode figure depend on the model's mood.
            "enable_thinking": false,
        ]
        // withoutEscapingSlashes: a LAN model id must not ship as `\/`.
        request.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw APIError.fromHTTP(code: code, body: data)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw URLError(.cannotParseResponse)
        }
        // No `timings` means the server measured nothing for us — publishing a
        // client-side stopwatch instead would be the 937-tok/s bug.
        guard let timings = json["timings"] as? [String: Any] else {
            throw APIError.badStatus(code: 200, detail: "response carried no timings block")
        }

        func number(_ key: String) -> Double {
            (timings[key] as? NSNumber)?.doubleValue ?? 0
        }
        let choice = (json["choices"] as? [[String: Any]])?.first
        let finish = choice?["finish_reason"] as? String ?? ""
        let content = returnsContent
            ? ((choice?["message"] as? [String: Any])?["content"] as? String ?? "")
            : ""

        return CompletionTimings(
            promptTokens: Int(number("prompt_n")),
            cachedTokens: Int(number("cached_n")),
            prefillMs: number("prompt_ms"),
            prefillTps: number("prompt_per_second"),
            completionTokens: Int(number("predicted_n")),
            decodeMs: number("predicted_ms"),
            decodeTps: number("predicted_per_second"),
            tokenizeMs: number("tokenize_ms"),
            finishReason: finish,
            content: content
        )
    }

    // MARK: - Agent Tool Calling

    struct ToolCall {
        let id: String
        let name: String
        let arguments: [String: String]
        let rawArguments: String
    }

    /// Read a cut's cause out of one streamed choice. Explicit repetition-loop
    /// details take precedence over finish_reason: current servers use "stop"
    /// for loop cuts, while older servers used "length". Without a recognized
    /// loop cause, only "length" indicates a max_tokens cut.
    ///
    /// Static and dictionary-shaped so it is testable without a live stream.
    static func truncationCause(fromChoice choice: [String: Any]?) -> TruncationNotice.Cause? {
        guard let choice else { return nil }
        if let details = choice["finish_details"] as? [String: Any],
           let type = details["type"] as? String, type == "repetition_loop" {
            return .repetitionLoop
        }
        return choice["finish_reason"] as? String == "length" ? .maxTokens : nil
    }

    /// Per-request overrides that come from the user's saved ServerOptions.
    /// Each field is optional — `nil` = leave it out of the request body and
    /// let the server's default win. Pre-built once at the call site (usually
    /// from `ServerOptions`) and passed through unchanged.
    struct RequestDefaults: Equatable {
        var topP: Double? = nil
        var topK: Int? = nil
        var repeatPenalty: Double? = nil
        var presencePenalty: Double? = nil
        var reasoningBudget: Int? = nil
        var enablePLD: Bool? = nil
        var enableDrafter: Bool? = nil
        var inheritGeneration = false
        var temperatureOverride: Double? = nil
        var maxTokensOverride: Int? = nil

        func applyGeneration(to body: inout [String: Any], maxTokens: Int, temperature: Double,
                             enableThinking: Bool, effort: String?) {
            if inheritGeneration {
                body["temperature"] = temperatureOverride
                body["max_tokens"] = maxTokensOverride
                body["top_p"] = topP
            } else {
                body["temperature"] = temperature
                body["top_p"] = topP ?? 0.95
                if maxTokens > 0 { body["max_tokens"] = maxTokens }
            }
            if inheritGeneration || enableThinking { body["enable_thinking"] = enableThinking }
            body["reasoning_effort"] = effort
            body["top_k"] = topK
            body["repeat_penalty"] = repeatPenalty
            body["presence_penalty"] = presencePenalty
            body["reasoning_budget_tokens"] = reasoningBudget
        }

        static let none = RequestDefaults()

        /// Build from the user's saved settings: per-request TriState overrides
        /// translate to optional booleans; numeric defaults are forwarded only
        /// when they differ from the canonical "off" value.
        ///
        /// topK=0 stays nil, and OMITTING it is not the same as sending 0 —
        /// the earlier comment here had that backwards. The server resolves an
        /// absent field through body > launch flags > the model's own
        /// `generation_config.json` (`resolveSamplingDefault`), so omitting
        /// hands the checkpoint's recommended cut to the request, while
        /// sending 0 DISABLES the cut. That matters more than it sounds:
        /// measured 2026-08-05 on a collapse-prone 4-bit MoE, off-distribution
        /// tokens spliced into generated code at 1.20 per 1000 tokens with
        /// top_k 0 against 0.04 with the card's top_k 20 — same model, same
        /// temperature. Omitting is the behaviour we want; the reason is the
        /// opposite of what was written here.
        static func from(_ opts: ServerOptions) -> RequestDefaults {
            var r = RequestDefaults()
            r.topP = opts.defaultTopP
            r.topK = opts.defaultTopK > 0 ? opts.defaultTopK : nil
            r.repeatPenalty = opts.defaultRepeatPenalty != 1.0 ? opts.defaultRepeatPenalty : nil
            r.presencePenalty = opts.defaultPresencePenalty != 0.0 ? opts.defaultPresencePenalty : nil
            r.reasoningBudget = opts.defaultReasoningBudget >= 0 ? opts.defaultReasoningBudget : nil
            r.enablePLD = opts.perRequestEnablePLD.asOptionalBool
            r.enableDrafter = opts.perRequestEnableDrafter.asOptionalBool
            return r
        }
    }

    func streamChat(
        port: UInt16,
        messages: [[String: Any]],
        maxTokens: Int = 2048,
        temperature: Double = 0.8,
        enableThinking: Bool = false,
        reasoningEffort: String? = nil,
        tools: [[String: Any]]? = nil,
        toolsJSON: String? = nil,
        defaults: RequestDefaults = .none,
        retryPolicy: RetryPolicy = .default,
        modelId: String? = nil,
        /// Extend the trailing assistant message rather than answering after
        /// it. The server needs this stated: a trailing assistant message is
        /// ordinary history on this endpoint unless the request says otherwise.
        continueFinalMessage: Bool = false
    ) -> AsyncThrowingStream<SSEEvent, Error> {
        AsyncThrowingStream { continuation in
            // Cancellation plumbing: AsyncThrowingStream does NOT propagate
            // consumer-side Task cancellation into the producer Task. Without
            // this wiring, clicking Stop in the UI cancels the outer agent
            // Task but the inner producer Task keeps pulling bytes from
            // URLSession — the server sees a healthy reader, keeps generating
            // tokens, GPU pegged for the rest of max_tokens.
            //
            // The fix: capture the producer Task and cancel it via
            // `continuation.onTermination`. Cancelling propagates into the
            // `for try await line in bytes.lines` loop inside performStream,
            // which closes the URLSessionDataTask, which FINs the TCP
            // connection, which surfaces to the server as `peerClosed → true`
            // on its next ts.next() iteration.
            let producerTask = Task {
                var lastError: Error?
                for attempt in 0...retryPolicy.maxRetries {
                    do {
                        try await self.performStream(
                            port: port, messages: messages,
                            maxTokens: maxTokens, temperature: temperature,
                            enableThinking: enableThinking,
                            reasoningEffort: reasoningEffort, tools: tools,
                            toolsJSON: toolsJSON,
                            defaults: defaults,
                            modelId: modelId,
                            continueFinalMessage: continueFinalMessage,
                            continuation: continuation
                        )
                        return  // success
                    } catch let error as URLError where Self.isRetryable(error) {
                        lastError = error
                        if attempt < retryPolicy.maxRetries {
                            let delay = retryPolicy.delay(for: attempt + 1)
                            print("[APIClient] Retry \(attempt + 1)/\(retryPolicy.maxRetries) after \(delay / 1_000_000)ms: \(error.code.rawValue)")
                            try? await Task.sleep(nanoseconds: delay)
                        }
                    } catch {
                        continuation.finish(throwing: error)
                        return
                    }
                }
                continuation.finish(throwing: lastError ?? URLError(.unknown))
            }
            continuation.onTermination = { _ in
                producerTask.cancel()
            }
        }
    }

    private static func isRetryable(_ error: URLError) -> Bool {
        switch error.code {
        case .networkConnectionLost, .notConnectedToInternet,
             .timedOut, .cannotConnectToHost, .cannotFindHost:
            return true
        default:
            return false
        }
    }

    static func chatRequestBody(messages: [[String: Any]], maxTokens: Int, temperature: Double,
                                enableThinking: Bool, reasoningEffort: String? = nil,
                                tools: [[String: Any]]? = nil, toolsJSON: String? = nil,
                                defaults: RequestDefaults = .none, modelId: String? = nil,
                                continueFinalMessage: Bool = false) throws -> Data {
        var body: [String: Any] = [
            "model": modelId ?? "mlx-serve", "messages": messages,
            "stream": true, "stream_options": ["include_usage": true],
        ]
        defaults.applyGeneration(to: &body, maxTokens: maxTokens, temperature: temperature,
                                 enableThinking: enableThinking, effort: reasoningEffort)
        if continueFinalMessage { body["continue_final_message"] = true }
        if let value = defaults.enablePLD { body["enable_pld"] = value }
        if let value = defaults.enableDrafter { body["enable_drafter"] = value }
        if toolsJSON == nil, let tools { body["tools"] = tools }
        let data = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])
        guard let toolsJSON else { return data }
        // Keep the tool schema's property order while sharing generation fields with plain chat.
        var spliced = String(decoding: data, as: UTF8.self)
        spliced.removeLast()
        spliced += ",\"tools\":\(toolsJSON)}"
        return Data(spliced.utf8)
    }

    private func performStream(
        port: UInt16,
        messages: [[String: Any]],
        maxTokens: Int,
        temperature: Double,
        enableThinking: Bool,
        reasoningEffort: String? = nil,
        tools: [[String: Any]]? = nil,
        toolsJSON: String? = nil,
        defaults: RequestDefaults = .none,
        modelId: String? = nil,
        continueFinalMessage: Bool = false,
        continuation: AsyncThrowingStream<SSEEvent, Error>.Continuation
    ) async throws {
        let url = serverURL(port: port, path: "/v1/chat/completions")
        var request = APIClient.request(url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("close", forHTTPHeaderField: "Connection")
        request.timeoutInterval = 300

        request.httpBody = try Self.chatRequestBody(messages: messages, maxTokens: maxTokens,
            temperature: temperature, enableThinking: enableThinking, reasoningEffort: reasoningEffort,
            tools: tools, toolsJSON: toolsJSON, defaults: defaults, modelId: modelId,
            continueFinalMessage: continueFinalMessage)

        let streamStart = Date()
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let statusCode = (response as? HTTPURLResponse)?.statusCode ?? -1
            // Drain a small slice of the body for context — the server typically returns a JSON error.
            var body = ""
            do {
                for try await line in bytes.lines.prefix(10) {
                    body += line + "\n"
                    if body.count > 800 { break }
                }
            } catch {}
            let snippet = body.trimmingCharacters(in: .whitespacesAndNewlines)
            print("[APIClient] Bad response: HTTP \(statusCode) body=\(snippet.prefix(400))")
            try? "Bad response: HTTP \(statusCode)\nBody: \(snippet)\n".write(toFile: NSString(string: "~/.mlx-serve/debug.log").expandingTildeInPath, atomically: true, encoding: .utf8)
            let detail = snippet.isEmpty ? "" : " — \(snippet.prefix(300))"
            continuation.finish(throwing: APIError.badStatus(code: statusCode, detail: String(detail)))
            return
        }

        try await Self.consumeChatLines(bytes.sseLines, streamStart: streamStart, continuation: continuation)
    }

    /// How a mid-stream server error reads inside the reply.
    nonisolated static func serverErrorText(_ message: String) -> String { "[Server Error: \(message)]" }

    static func consumeChatLines<Lines: AsyncSequence>(
        _ lines: Lines,
        streamStart: Date = Date(),
        continuation: AsyncThrowingStream<SSEEvent, Error>.Continuation
    ) async throws where Lines.Element == String {
        var firstTokenTime: Date?
        // Accumulate tool call deltas across chunks, keyed by index
        var pendingToolCalls: [String: (id: String, name: String, args: String)] = [:]
        var hasToolCalls = false
        var emittedToolCalls = false
        var loopCut = false
        var sawEnd = false
        var brokeOff = false
        // Accumulated assistant content — used as last-resort source for tool-call
        // recovery when the server streams <tool_call> blocks as plain content
        // (e.g. some Qwen MoE outputs an older binary failed to parse).
        var contentAccumulator = ""

        for try await line in lines {
            guard line.hasPrefix("data: ") else { continue }
            let payload = String(line.dropFirst(6))
            if payload == "[DONE]" {
                sawEnd = true
                continuation.yield(.done)
                break
            }

            guard let jsonData = payload.data(using: .utf8),
                  let chunk = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
                continue
            }

            // Check for server-side error events
            if let error = chunk["error"] as? [String: Any],
               let message = error["message"] as? String {
                continuation.yield(.content("\n\n" + Self.serverErrorText(message)))
                continuation.yield(.serverError(message))
                continuation.yield(.done)
                continuation.finish()
                return
            }

            // Parse usage from final chunk. Prefer the server's authoritative
            // decode throughput (`timings.predicted_per_second`, llama.cpp shape)
            // when present — it measures actual GPU decode time, not
            // wall-clock-plus-SSE-buffering. Falls back to client wall-clock for
            // older mlx-serve builds and OpenAI-compat endpoints that don't
            // emit the field.
            if let usage = chunk["usage"] as? [String: Any], usage["prompt_tokens"] != nil {
                let prompt = usage["prompt_tokens"] as? Int ?? 0
                let completion = usage["completion_tokens"] as? Int ?? 0
                let total = usage["total_tokens"] as? Int ?? 0
                let tps: Double = {
                    if let timings = chunk["timings"] as? [String: Any],
                       let serverTps = (timings["predicted_per_second"] as? Double)
                        ?? (timings["predicted_per_second"] as? Int).map(Double.init),
                       serverTps > 0 {
                        return serverTps
                    }
                    let elapsed = Date().timeIntervalSince(firstTokenTime ?? streamStart)
                    return elapsed > 0 ? Double(completion) / elapsed : 0
                }()
                continuation.yield(.usage(TokenUsage(
                    promptTokens: prompt, completionTokens: completion,
                    totalTokens: total, tokensPerSecond: tps
                )))
            }

            guard let choices = chunk["choices"] as? [[String: Any]] else { continue }
            // Explicit loop details identify an intentional cut even with
            // finish_reason "stop"; bare "length" identifies a max_tokens cap.
            if let reason = choices.first?["finish_reason"] as? String {
                sawEnd = true
                // Our server says "abort" when it stops under a reply, then sends [DONE].
                if reason == "abort" || reason == "error" { brokeOff = true }
            }
            if let cause = Self.truncationCause(fromChoice: choices.first) {
                loopCut = loopCut || TruncationNotice.endsTurn(cause: cause)
                continuation.yield(.truncated(cause))
            }
            let delta = choices.first?["delta"] as? [String: Any] ?? [:]
            if firstTokenTime == nil {
                firstTokenTime = Date()
            }

            if let content = delta["content"] as? String, !content.isEmpty {
                contentAccumulator += content
                continuation.yield(.content(content))
            }
            if let reasoning = delta["reasoning_content"] as? String, !reasoning.isEmpty {
                continuation.yield(.reasoning(reasoning))
            }

            // Accumulate tool call deltas
            if let tcArray = delta["tool_calls"] as? [[String: Any]] {
                hasToolCalls = true
                for tc in tcArray {
                    let idx = "\(tc["index"] as? Int ?? 0)"
                    var existing = pendingToolCalls[idx] ?? (id: "", name: "", args: "")
                    if let id = tc["id"] as? String {
                        existing.id = id
                    }
                    if let function = tc["function"] as? [String: Any] {
                        if let name = function["name"] as? String {
                            existing.name = name
                        }
                        if let args = function["arguments"] as? String {
                            existing.args += args
                        } else if let argsDict = function["arguments"] as? [String: Any] {
                            // Server sent arguments as object instead of string — serialize it
                            if let data = try? JSONSerialization.data(withJSONObject: argsDict),
                               let str = String(data: data, encoding: .utf8) {
                                existing.args += str
                            }
                            Self.appendToolLog("ARGS_AS_OBJECT: name=\(existing.name) args=\(argsDict)")
                        } else if function["arguments"] != nil {
                            // Arguments present but not String or Dict — log the actual type
                            Self.appendToolLog("ARGS_UNKNOWN_TYPE: name=\(existing.name) type=\(type(of: function["arguments"]!)) raw=\(function["arguments"]!)")
                        }
                    }
                    pendingToolCalls[idx] = existing
                }
            }

            // "length" + accumulated calls = a TRUNCATED tool call (max_tokens or
            // server stall-timeout cut it mid-args). Deliver the salvaged calls so
            // the agent loop's truncation branch (maxTokensHit && !calls.isEmpty)
            // fires the chunk-and-retry nudge — before this, the server hid the
            // cut behind finish_reason "tool_calls" and the model got blamed for
            // "omitting" content it actually generated.
            if !loopCut, let fr = choices.first?["finish_reason"] as? String, fr == "tool_calls" || fr == "length" {
                var calls: [ToolCall] = []
                for (_, tc) in pendingToolCalls.sorted(by: { $0.key < $1.key }) {
                    Self.appendToolLog("EMIT: name=\(tc.name) rawArgs=\(tc.args.prefix(500))")
                    let args = Self.parseToolCallArgs(tc.args, toolName: tc.name)
                    Self.appendToolLog("PARSED: name=\(tc.name) keys=\(args.keys.sorted().joined(separator: ","))")
                    calls.append(ToolCall(id: tc.id, name: tc.name, arguments: args, rawArguments: tc.args))
                }
                if !calls.isEmpty {
                    continuation.yield(.toolCalls(calls))
                    emittedToolCalls = true
                }
            }
        }

        // Fallback: emit tool calls if stream ended without finish_reason
        if !loopCut && !brokeOff && hasToolCalls && !pendingToolCalls.isEmpty && !emittedToolCalls {
            Self.appendToolLog("FALLBACK_EMIT: no finish_reason, pending=\(pendingToolCalls.count)")
            var calls: [ToolCall] = []
            for (_, tc) in pendingToolCalls.sorted(by: { $0.key < $1.key }) {
                if tc.name.isEmpty { continue }
                Self.appendToolLog("FALLBACK: name=\(tc.name) rawArgs=\(tc.args.prefix(500))")
                let args = Self.parseToolCallArgs(tc.args, toolName: tc.name)
                calls.append(ToolCall(id: tc.id, name: tc.name, arguments: args, rawArguments: tc.args))
                emittedToolCalls = true
            }
            if !calls.isEmpty {
                continuation.yield(.toolCalls(calls))
            }
        }

        // Last-resort: server emitted no tool_calls deltas at all but the
        // assistant content contains <tool_call>...</tool_call> blocks (older
        // server binary / unrecognized format). Recover them from content.
        if !loopCut && !brokeOff && !emittedToolCalls && contentAccumulator.contains("<tool_call>") {
            let recovered = Self.extractToolCallsFromContent(contentAccumulator)
            if !recovered.isEmpty {
                Self.appendToolLog("CONTENT_SCAN_RECOVER: count=\(recovered.count)")
                continuation.yield(.toolCalls(recovered))
                emittedToolCalls = true
            }
        }

        // No end signal, or an aborted one: the server went away mid-reply.
        // A cancelled read is not a failure.
        if (!sawEnd || brokeOff) && !emittedToolCalls && !Task.isCancelled {
            continuation.yield(.serverError(L10n.text("The connection closed before the reply finished.")))
        }

        continuation.finish()
    }

    /// Extract `<tool_call>{json}</tool_call>` blocks from assistant content.
    /// Handles both standard `{"name":"x","arguments":{...}}` and flat
    /// `{"name":"x","key":"value"}` shapes.
    static func extractToolCallsFromContent(_ content: String) -> [ToolCall] {
        var calls: [ToolCall] = []
        var cursor = content.startIndex
        var index = 0
        while let openRange = content.range(of: "<tool_call>", range: cursor..<content.endIndex) {
            guard let closeRange = content.range(of: "</tool_call>", range: openRange.upperBound..<content.endIndex) else {
                break
            }
            let body = content[openRange.upperBound..<closeRange.lowerBound]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            cursor = closeRange.upperBound

            guard let data = body.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = obj["name"] as? String, !name.isEmpty else {
                continue
            }

            // Locate args: prefer "arguments" / "parameters", else synthesize
            // from non-metadata top-level keys (Qwen MoE flat shape).
            var argsDict: [String: Any] = [:]
            if let nested = obj["arguments"] as? [String: Any] {
                argsDict = nested
            } else if let nestedStr = obj["arguments"] as? String,
                      let d = nestedStr.data(using: .utf8),
                      let parsed = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                argsDict = parsed
            } else if let nested = obj["parameters"] as? [String: Any] {
                argsDict = nested
            } else {
                for (k, v) in obj {
                    if k == "name" || k == "id" || k == "type" { continue }
                    argsDict[k] = v
                }
            }
            if argsDict.isEmpty { continue }

            let argsJSON = (try? JSONSerialization.data(withJSONObject: argsDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
            let argsStrings: [String: String] = argsDict.reduce(into: [:]) { acc, kv in
                if let s = kv.value as? String {
                    acc[kv.key] = s
                } else if JSONSerialization.isValidJSONObject([kv.value]),
                          let data = try? JSONSerialization.data(withJSONObject: [kv.value]),
                          let arrStr = String(data: data, encoding: .utf8),
                          arrStr.count >= 2 {
                    // strip the wrapping `[...]`
                    acc[kv.key] = String(arrStr.dropFirst().dropLast())
                } else {
                    acc[kv.key] = "\(kv.value)"
                }
            }
            calls.append(ToolCall(
                id: "call_recovered_\(index)",
                name: name,
                arguments: argsStrings,
                rawArguments: argsJSON
            ))
            index += 1
        }
        return calls
    }

    /// Parse tool call arguments JSON string into a dictionary.
    /// Logs a warning when parsing fails so we can diagnose intermittent issues.
    private static func parseToolCallArgs(_ argsString: String, toolName: String) -> [String: String] {
        guard !argsString.isEmpty else {
            print("[APIClient] WARNING: empty arguments for tool '\(toolName)'")
            return [:]
        }
        // Try parsing as-is first; if it fails, attempt repair of truncated JSON
        var dict: [String: Any]?
        if let data = argsString.data(using: .utf8) {
            dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        if dict == nil {
            // Attempt to repair truncated JSON by closing open strings and braces/brackets
            var repaired = argsString
            // Close unclosed string literal
            let unescapedQuotes = repaired.replacingOccurrences(of: "\\\"", with: "").filter { $0 == "\"" }.count
            if unescapedQuotes % 2 != 0 { repaired += "\"" }
            // Track unmatched braces/brackets outside quoted regions and close them
            var closers: [Character] = []
            var inStr = false
            var escaped = false
            for ch in repaired {
                if escaped { escaped = false; continue }
                if ch == "\\" && inStr { escaped = true; continue }
                if ch == "\"" { inStr.toggle(); continue }
                if inStr { continue }
                switch ch {
                case "{": closers.append("}")
                case "[": closers.append("]")
                case "}": if closers.last == "}" { closers.removeLast() }
                case "]": if closers.last == "]" { closers.removeLast() }
                default: break
                }
            }
            for closer in closers.reversed() {
                repaired.append(closer)
            }
            if let data = repaired.data(using: .utf8) {
                dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                if dict != nil {
                    print("[APIClient] Repaired truncated JSON for tool '\(toolName)'")
                }
            }
        }
        guard let dict else {
            // JSON repair failed — try to salvage path for file tools
            if toolName == "writeFile" || toolName == "editFile" {
                if let path = extractPathFromTruncatedJSON(argsString) {
                    appendToolLog("SALVAGED_PATH: name=\(toolName) path=\(path)")
                    return ["path": path]
                }
            }
            print("[APIClient] WARNING: failed to parse arguments for tool '\(toolName)': \(argsString.prefix(500))")
            return [:]
        }
        var result: [String: String] = [:]
        for (k, v) in dict {
            if let s = v as? String {
                result[k] = s
            } else if v is NSNull {
                // skip null values
            } else if v is [Any] || v is [String: Any] {
                // Nested arrays/objects — serialize to JSON string
                if let jsonData = try? JSONSerialization.data(withJSONObject: v),
                   let jsonStr = String(data: jsonData, encoding: .utf8) {
                    result[k] = jsonStr
                } else {
                    result[k] = "\(v)"
                }
            } else {
                // Numbers, bools, other scalars
                result[k] = "\(v)"
            }
        }
        // Clean path: models sometimes over-escape, producing paths with literal quotes
        let fileTools: Set<String> = ["writeFile", "readFile", "editFile"]
        if fileTools.contains(toolName), let rawPath = result["path"] {
            let cleaned = cleanPath(rawPath)
            if cleaned != rawPath {
                result["path"] = cleaned
                appendToolLog("CLEANED_PATH: name=\(toolName) raw=\(rawPath) cleaned=\(cleaned)")
            }
        }
        // Layer 2: extract path from truncated JSON when parsing succeeded but path is missing
        if (toolName == "writeFile" || toolName == "editFile") && result["path"] == nil {
            if let path = extractPathFromTruncatedJSON(argsString) {
                result["path"] = path
                appendToolLog("RECOVERED_PATH: name=\(toolName) path=\(path)")
            }
        }
        if result.isEmpty && !dict.isEmpty {
            print("[APIClient] WARNING: all values lost during conversion for tool '\(toolName)': keys=\(dict.keys.joined(separator: ","))")
        }
        return result
    }

    /// Extract `"path"` value from truncated/malformed JSON via string search.
    /// Works even when JSONSerialization fails to parse the full args string.
    private static func extractPathFromTruncatedJSON(_ json: String) -> String? {
        guard let keyRange = json.range(of: "\"path\"") else { return nil }
        let afterKey = json[keyRange.upperBound...]
        guard let colonIdx = afterKey.firstIndex(of: ":") else { return nil }
        let afterColon = afterKey[afterKey.index(after: colonIdx)...]
            .drop(while: { $0 == " " || $0 == "\t" || $0 == "\n" || $0 == "\r" })
        guard afterColon.first == "\"" else { return nil }
        let valueStart = afterColon.index(after: afterColon.startIndex)
        // Walk to closing quote, respecting backslash escapes
        var i = valueStart
        while i < afterColon.endIndex {
            if afterColon[i] == "\\" {
                i = afterColon.index(after: i)
                if i < afterColon.endIndex { i = afterColon.index(after: i) }
                continue
            }
            if afterColon[i] == "\"" {
                var value = String(afterColon[valueStart..<i])
                value = value
                    .replacingOccurrences(of: "\\\"", with: "\"")
                    .replacingOccurrences(of: "\\\\", with: "\\")
                    .replacingOccurrences(of: "\\/", with: "/")
                return cleanPath(value)
            }
            i = afterColon.index(after: i)
        }
        // String truncated before closing quote — use what we have
        let partial = String(afterColon[valueStart...])
        return partial.isEmpty ? nil : cleanPath(partial)
    }

    /// Strip spurious surrounding quotes and whitespace from a path.
    /// Models sometimes over-escape paths, producing `"\"app.py\""` which after
    /// JSON unescaping becomes `"app.py"` with literal quote characters.
    private static func cleanPath(_ path: String) -> String {
        var p = path.trimmingCharacters(in: .whitespacesAndNewlines)
        // Strip one layer of surrounding double quotes
        while p.count >= 2 && p.hasPrefix("\"") && p.hasSuffix("\"") {
            p = String(p.dropFirst().dropLast())
        }
        return p
    }

    /// Append a line to ~/.mlx-serve/tool-calls.log for debugging tool call parsing.
    private static func appendToolLog(_ message: String) {
        let path = NSString(string: "~/.mlx-serve/tool-calls.log").expandingTildeInPath
        let line = "[\(ISO8601DateFormatter().string(from: Date()))] \(message)\n"
        if let handle = FileHandle(forWritingAtPath: path) {
            handle.seekToEndOfFile()
            handle.write(line.data(using: .utf8) ?? Data())
            handle.closeFile()
        } else {
            try? line.write(toFile: path, atomically: true, encoding: .utf8)
        }
    }
}

// MARK: - SSE framing

/// A byte stream's lines, ended by LF or CRLF only. `bytes.lines` also ends one at U+2028,
/// U+2029 and U+0085, which the server's JSON carries raw, and the split `data:` line was dropped.
struct SSELines<Bytes: AsyncSequence>: AsyncSequence where Bytes.Element == UInt8 {
    typealias Element = String
    let bytes: Bytes

    struct AsyncIterator: AsyncIteratorProtocol {
        var bytes: Bytes.AsyncIterator

        mutating func next() async throws -> String? {
            var line: [UInt8] = []
            while let byte = try await bytes.next() {
                if byte == UInt8(ascii: "\n") {
                    if line.last == UInt8(ascii: "\r") { line.removeLast() }
                    return String(decoding: line, as: UTF8.self)
                }
                line.append(byte)
            }
            return line.isEmpty ? nil : String(decoding: line, as: UTF8.self)
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(bytes: bytes.makeAsyncIterator()) }
}

extension AsyncSequence where Element == UInt8 {
    var sseLines: SSELines<Self> { SSELines(bytes: self) }
}
