import XCTest
import Foundation
@testable import MLXCore

// MARK: - Repository URL parsing

final class HFSearchTargetParsingTests: XCTestCase {

    func testParsesCanonicalHuggingFaceURLs() {
        let cases: [(String, String)] = [
            ("https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
            ("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/", "mistralai/NemoChonk-Nano-95B-A7B-Preview"),
            ("https://huggingface.co/org/repo/tree/main", "org/repo"),
            ("https://huggingface.co/org/repo/blob/main/config.json", "org/repo"),
            ("https://huggingface.co/org/repo/resolve/main/model.Q4_K_M.gguf", "org/repo"),
            ("https://huggingface.co/org/repo?tab=files#readme", "org/repo"),
            ("https://www.huggingface.co/org/repo", "org/repo"),
            ("https://hf.co/org/repo", "org/repo"),
            ("https://www.hf.co/org/repo/tree/main", "org/repo"),
            ("http://huggingface.co/org/repo", "org/repo"),
            ("  https://huggingface.co/org/repo  \n", "org/repo"),
        ]
        for (input, expected) in cases {
            XCTAssertEqual(
                HFSearchService.searchTarget(for: input, hubBase: "https://huggingface.co"),
                .repo(id: expected, isExplicitURL: true),
                "input: \(input)"
            )
        }
    }

    func testParsesSchemeLessHuggingFaceHostURLs() {
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "huggingface.co/mistralai/Mistral-7B-v0.3", hubBase: "https://huggingface.co"),
            .repo(id: "mistralai/Mistral-7B-v0.3", isExplicitURL: true)
        )
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "hf.co/org/repo/tree/main", hubBase: "https://huggingface.co"),
            .repo(id: "org/repo", isExplicitURL: true)
        )
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "hf-mirror.com/org/repo", hubBase: "https://hf-mirror.com"),
            .repo(id: "org/repo", isExplicitURL: true)
        )
    }

    func testParsesConfiguredMirrorURLsIncludingSubpaths() {
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "https://hf-mirror.com/org/repo/tree/main", hubBase: "https://hf-mirror.com"),
            .repo(id: "org/repo", isExplicitURL: true)
        )
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "http://127.0.0.1:8123/hub/org/repo", hubBase: "http://127.0.0.1:8123/hub"),
            .repo(id: "org/repo", isExplicitURL: true)
        )
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "https://huggingface.co/org/repo", hubBase: "https://hf-mirror.com"),
            .repo(id: "org/repo", isExplicitURL: true)
        )
    }

    func testRejectsNonModelHuggingFaceURLsAndForeignHosts() {
        let nonTargets = [
            "https://huggingface.co/datasets/org/repo",
            "https://huggingface.co/spaces/org/repo",
            "https://huggingface.co/docs/transformers/index",
            "https://huggingface.co/models",
            "https://huggingface.co/settings/tokens",
            "https://github.com/org/repo",
            "ftp://huggingface.co/org/repo",
        ]
        for input in nonTargets {
            XCTAssertEqual(
                HFSearchService.searchTarget(for: input, hubBase: "https://huggingface.co"),
                .query(input),
                "should not parse as repo: \(input)"
            )
        }
    }

    func testParsesBareRepositoryIDsAndLeavesSearchQueriesAlone() {
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "mistralai/Mistral-7B-Instruct-v0.3"),
            .repo(id: "mistralai/Mistral-7B-Instruct-v0.3", isExplicitURL: false)
        )
        XCTAssertEqual(
            HFSearchService.searchTarget(for: "  01-ai/Yi_1.5-9B/ "),
            .repo(id: "01-ai/Yi_1.5-9B", isExplicitURL: false)
        )

        for query in ["", "   ", "gemma 4", "qwen3.5", "a/b/c", "org/", "/repo", "../etc", "foo / bar"] {
            let expected = query.trimmingCharacters(in: .whitespacesAndNewlines)
            XCTAssertEqual(
                HFSearchService.searchTarget(for: query),
                .query(expected),
                "query: \(query)"
            )
        }
    }

    func testDirectModelURLRespectsHubEndpointAndToken() {
        let mirrorEnv = ["HF_ENDPOINT": "https://hf-mirror.com", "HF_TOKEN": "tok-123"]
        let url = HFSearchService.directModelURL(repoId: "mistralai/Mistral-7B-Instruct-v0.3", environment: mirrorEnv)
        XCTAssertEqual(url?.absoluteString, "https://hf-mirror.com/api/models/mistralai/Mistral-7B-Instruct-v0.3")
        XCTAssertEqual(DownloadManager.hfHeaders(for: url!, environment: mirrorEnv), ["Authorization": "Bearer tok-123"])
        XCTAssertEqual(
            DownloadManager.hfHeaders(for: URL(string: "https://huggingface.co/api/models/org/repo")!, environment: mirrorEnv),
            [:]
        )
    }
}

// MARK: - Mocking repository lookups and downloads with URLProtocol

private final class HFDirectStubProtocol: URLProtocol {
    struct StubResponse {
        let statusCode: Int
        let body: Data
    }

    private static let lock = NSLock()
    private static var handlers: [String: (URLRequest) -> StubResponse] = [:]
    private(set) static var recordedRequests: [URLRequest] = []

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        handlers = [:]
        recordedRequests = []
    }

    static func setHandler(path: String, handler: @escaping (URLRequest) -> StubResponse) {
        lock.lock()
        defer { lock.unlock() }
        handlers[path] = handler
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        Self.lock.lock()
        Self.recordedRequests.append(request)
        let handler = Self.handlers[path]
        Self.lock.unlock()

        let stub = handler?(request) ?? StubResponse(statusCode: 404, body: Data())
        let resp = HTTPURLResponse(url: request.url!, statusCode: stub.statusCode, httpVersion: "HTTP/1.1", headerFields: nil)!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: stub.body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@MainActor
final class HFDirectLookupTests: XCTestCase {
    private var savedSession: URLSession!
    private var tempRoot: String!

    override func setUpWithError() throws {
        tempRoot = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("mlx-serve-direct-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(atPath: tempRoot, withIntermediateDirectories: true)
        savedSession = DownloadSession.shared
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HFDirectStubProtocol.self]
        DownloadSession.shared = URLSession(configuration: config)
        HFDirectStubProtocol.reset()
    }

    override func tearDownWithError() throws {
        DownloadSession.shared.invalidateAndCancel()
        DownloadSession.shared = savedSession
        HFDirectStubProtocol.reset()
        try? FileManager.default.removeItem(atPath: tempRoot)
    }

    func testDirectLookupBypassesTagFilterAndRespectsMirrorAndToken() async throws {
        let env = ["HF_ENDPOINT": "https://mirror.example.test", "HF_TOKEN": "hf_secret_abc"]
        let repoId = "mistralai/Mistral-7B-Instruct-v0.3"
        let modelJSON = """
        {
            "id": "mistralai/Mistral-7B-Instruct-v0.3",
            "downloads": 1429084,
            "likes": 2896,
            "lastModified": "2025-12-03T12:13:48.000Z",
            "pipeline_tag": "text-generation",
            "tags": ["vllm", "safetensors", "mistral"],
            "config": {"model_type": "mistral"}
        }
        """
        let treeJSON = """
        [
            {"type": "file", "path": "config.json", "size": 600},
            {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 5000000000},
            {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 9500000000}
        ]
        """
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)") { req in
            XCTAssertEqual(req.url?.host, "mirror.example.test")
            XCTAssertEqual(req.value(forHTTPHeaderField: "Authorization"), "Bearer hf_secret_abc")
            return .init(statusCode: 200, body: Data(modelJSON.utf8))
        }
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)/tree/main") { req in
            XCTAssertEqual(req.url?.host, "mirror.example.test")
            XCTAssertEqual(req.value(forHTTPHeaderField: "Authorization"), "Bearer hf_secret_abc")
            return .init(statusCode: 200, body: Data(treeJSON.utf8))
        }

        let service = HFSearchService(environmentProvider: { env })
        service.format = .other
        service.searchQuery = "https://huggingface.co/\(repoId)/tree/main"
        await service.search()

        XCTAssertNil(service.error)
        XCTAssertTrue(service.isDirectLookup)
        XCTAssertFalse(service.hasMore)
        XCTAssertEqual(service.models.count, 1)
        XCTAssertEqual(service.models[0].id, repoId)
        XCTAssertNil(service.models[0].incompatibleReason)
        XCTAssertEqual(service.models[0].estimatedSizeBytes, 14_500_000_000)

        let paths = HFDirectStubProtocol.recordedRequests.compactMap { $0.url?.path }
        XCTAssertEqual(paths, ["/api/models/\(repoId)", "/api/models/\(repoId)/tree/main"])
    }

    func testDirectLookupDetectsMistralNativeParamsFormatWithoutArchTags() async throws {
        let repoId = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        let modelJSON = """
        {
            "id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "downloads": 38728,
            "likes": 2702,
            "pipeline_tag": "image-text-to-text",
            "tags": ["vLLM", "conversational", "image-text-to-text"],
            "config": {}
        }
        """
        let treeJSON = """
        [
            {"type": "file", "path": "params.json", "size": 3908},
            {"type": "file", "path": "tekken.json", "size": 33528416},
            {"type": "file", "path": "consolidated.safetensors.index.json", "size": 5169469},
            {"type": "file", "path": "consolidated-00001-of-00002.safetensors", "size": 30000000000},
            {"type": "file", "path": "consolidated-00002-of-00002.safetensors", "size": 33300000000}
        ]
        """
        let paramsJSON = #"{"dim": 3072, "hybrid_layer_pattern": "M-M*E", "gdp": {"n_qk_heads": 24}}"#

        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)") { _ in
            .init(statusCode: 200, body: Data(modelJSON.utf8))
        }
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)/tree/main") { _ in
            .init(statusCode: 200, body: Data(treeJSON.utf8))
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/params.json") { _ in
            .init(statusCode: 200, body: Data(paramsJSON.utf8))
        }

        let service = HFSearchService(environmentProvider: { [:] })
        service.searchQuery = repoId
        await service.search()

        XCTAssertNil(service.error)
        XCTAssertEqual(service.models.count, 1)
        XCTAssertEqual(service.models[0].config?.modelType, "mistral_large5")
        XCTAssertTrue(service.models[0].isSupportedArchitecture)
        XCTAssertNil(service.models[0].incompatibleReason)
        XCTAssertEqual(service.models[0].estimatedSizeBytes, 63_300_000_000)
    }

    func testBareRepoIdFallsBackToTagSearchOn404WhileExplicitURLReportsError() async throws {
        let missingRepo = "mlx-community/gemma"
        let fallbackModel = """
        [{"id": "mlx-community/gemma-4-e2b-it-4bit", "downloads": 500, "tags": ["mlx", "gemma4"]}]
        """
        HFDirectStubProtocol.setHandler(path: "/api/models/\(missingRepo)") { _ in
            .init(statusCode: 404, body: Data())
        }
        HFDirectStubProtocol.setHandler(path: "/api/models") { req in
            let q = URLComponents(url: req.url!, resolvingAgainstBaseURL: false)?.queryItems?
                .first(where: { $0.name == "search" })?.value
            XCTAssertEqual(q, missingRepo)
            return .init(statusCode: 200, body: Data(fallbackModel.utf8))
        }

        let service = HFSearchService(environmentProvider: { [:] })
        service.searchQuery = missingRepo
        await service.search()

        XCTAssertNil(service.error)
        XCTAssertFalse(service.isDirectLookup)
        XCTAssertEqual(service.models.map(\.id), ["mlx-community/gemma-4-e2b-it-4bit"])

        // What the Hub really sends a caller without a token.
        HFDirectStubProtocol.setHandler(path: "/api/models/\(missingRepo)") { _ in
            .init(statusCode: 401, body: Data())
        }
        await service.search()
        XCTAssertNil(service.error)
        XCTAssertEqual(service.models.map(\.id), ["mlx-community/gemma-4-e2b-it-4bit"])
        HFDirectStubProtocol.setHandler(path: "/api/models/\(missingRepo)") { _ in
            .init(statusCode: 404, body: Data())
        }

        service.searchQuery = "https://huggingface.co/\(missingRepo)"
        await service.search()

        XCTAssertTrue(service.models.isEmpty)
        XCTAssertFalse(service.hasMore)
        XCTAssertEqual(service.error, "Repository not found: \(missingRepo) (HTTP 404)")
    }

    func testDirectLookupAuthErrorSurfacesClearMessage() async throws {
        let repoId = "meta-llama/Llama-3.1-8B-Instruct"
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)") { _ in
            .init(statusCode: 401, body: Data())
        }

        let service = HFSearchService(environmentProvider: { [:] })
        service.searchQuery = "https://huggingface.co/\(repoId)"
        await service.search()

        XCTAssertTrue(service.models.isEmpty)
        XCTAssertFalse(service.hasMore)
        XCTAssertTrue(service.error?.contains("401") == true)
        XCTAssertTrue(service.error?.contains(repoId) == true)
    }

    func testUntaggedGgufRepoIsDetectedFromTreeDuringDirectLookup() async throws {
        let repoId = "someone/untagged-gguf"
        let modelJSON = """
        {"id": "someone/untagged-gguf", "tags": ["safetensors-missing"], "pipeline_tag": "text-generation"}
        """
        let treeJSON = """
        [
            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 2500000000},
            {"type": "file", "path": "model-Q8_0.gguf", "size": 4500000000}
        ]
        """
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)") { _ in
            .init(statusCode: 200, body: Data(modelJSON.utf8))
        }
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)/tree/main") { _ in
            .init(statusCode: 200, body: Data(treeJSON.utf8))
        }

        let service = HFSearchService(environmentProvider: { [:] })
        service.searchQuery = "https://huggingface.co/\(repoId)"
        await service.search()

        XCTAssertEqual(service.models.count, 1)
        XCTAssertTrue(service.models[0].isGgufRepo)
        XCTAssertEqual(service.models[0].ggufMinSizeBytes, 2_500_000_000)
        XCTAssertEqual(service.models[0].ggufMaxSizeBytes, 4_500_000_000)
    }

    func testMistralConsolidatedRepoDownloadAndReadiness() async throws {
        let repoId = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        let paramsData = Data(#"{"dim": 3072, "hybrid_layer_pattern": "M-M*E", "gdp": {"n_qk_heads": 24}}"#.utf8)
        let tekkenData = Data(#"{"vocab": []}"#.utf8)
        let shardData = Data(repeating: 0x2A, count: 2 << 20)
        let indexData = Data(#"{"metadata": {}, "weight_map": {"tok_embeddings.weight": "consolidated-00001-of-00002.safetensors", "layers.0.weight": "shards/consolidated-00002-of-00002.safetensors"}}"#.utf8)
        let tree: [[String: Any]] = [
            ["path": "params.json", "type": "file", "size": paramsData.count],
            ["path": "tekken.json", "type": "file", "size": tekkenData.count],
            ["path": "consolidated.safetensors.index.json", "type": "file", "size": indexData.count],
            ["path": "consolidated-00001-of-00002.safetensors", "type": "file", "size": shardData.count],
            ["path": "shards/consolidated-00002-of-00002.safetensors", "type": "file", "size": shardData.count],
        ]
        let treeBytes = try JSONSerialization.data(withJSONObject: tree)
        HFDirectStubProtocol.setHandler(path: "/api/models/\(repoId)/tree/main") { _ in
            .init(statusCode: 200, body: treeBytes)
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/params.json") { _ in
            .init(statusCode: 200, body: paramsData)
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/tekken.json") { _ in
            .init(statusCode: 200, body: tekkenData)
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/consolidated.safetensors.index.json") { _ in
            .init(statusCode: 200, body: indexData)
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/consolidated-00001-of-00002.safetensors") { _ in
            .init(statusCode: 200, body: shardData)
        }
        HFDirectStubProtocol.setHandler(path: "/\(repoId)/resolve/main/shards/consolidated-00002-of-00002.safetensors") { _ in
            .init(statusCode: 200, body: shardData)
        }

        let manager = DownloadManager(modelsRoot: tempRoot)
        await manager.download(repoId: repoId, alertOnFailure: false)

        XCTAssertEqual(manager.downloads[repoId]?.status, .completed, manager.downloads[repoId]?.error ?? "")
        XCTAssertTrue(manager.isReady(repoId))
        // Not the instance's own scan, which also reads this Mac's LM Studio and Hugging Face folders.
        let local = DownloadManager.discoverLocalModels(DownloadManager.LocalScanInputs(
            ownedRoots: [tempRoot], lmStudioRoot: nil, huggingFaceRoot: nil,
            customRoot: nil, toolRoots: [], inFlightDirs: []
        ))
        XCTAssertEqual(local.map(\.modelType), ["mistral_large5"])
        XCTAssertTrue(local[0].isChatPickable)
    }
}
