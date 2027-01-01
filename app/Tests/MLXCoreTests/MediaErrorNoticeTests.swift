import AppKit
import Foundation
import XCTest
@testable import MLXCore

final class MediaErrorNoticeTests: XCTestCase {

    private func makeModel(
        name: String,
        loaded: Bool = true,
        bytesResident: UInt64 = 0,
        modality: String? = nil,
        lanPeer: String? = nil,
        provider: String? = nil
    ) -> ModelInfo {
        ModelInfo(
            name: name,
            quantBits: 4,
            layers: 0,
            hiddenSize: 0,
            vocabSize: 0,
            contextLength: 0,
            modelMaxTokens: 0,
            loaded: loaded,
            bytesResident: bytesResident,
            lanPeer: lanPeer ?? provider,
            provider: provider,
            modality: modality
        )
    }

    private struct FakeUnloadError: LocalizedError {
        let detail: String
        var errorDescription: String? { detail }
    }

    /// Loopback HTTP/1.1 stub on `127.0.0.1:0` so service retry and unload tests
    /// exercise real `ServerManager` + `APIClient` + `URLSession` requests.
    private final class StubHTTPServer {
        struct Request {
            let method: String
            let path: String
            let body: Data
            var jsonBody: [String: Any]? {
                (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
            }
        }
        struct Response {
            let status: Int
            let contentType: String
            let body: Data
            static func json(_ obj: Any) -> Response { json(200, obj) }
            static func json(_ status: Int, _ obj: Any) -> Response {
                let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.withoutEscapingSlashes])) ?? Data("{}".utf8)
                return Response(status: status, contentType: "application/json", body: data)
            }
            static func sse(_ events: [[String: Any]]) -> Response {
                var text = ""
                for ev in events {
                    if let d = try? JSONSerialization.data(withJSONObject: ev, options: [.withoutEscapingSlashes]),
                       let s = String(data: d, encoding: .utf8) {
                        text += "data: \(s)\n\n"
                    }
                }
                return Response(status: 200, contentType: "text/event-stream", body: Data(text.utf8))
            }
        }

        let port: UInt16
        private let listenFd: Int32
        private let stopLock = NSLock()
        private var stopped = false
        private let queue = DispatchQueue(label: "StubHTTPServer.accept", attributes: .concurrent)

        init(handler: @escaping (Request) -> Response) throws {
            let fd = socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { throw XCTSkip("socket() failed") }
            var reuse: Int32 = 1
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
            var addr = sockaddr_in()
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_addr.s_addr = inet_addr("127.0.0.1")
            addr.sin_port = 0
            let bindRes = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard bindRes == 0, Darwin.listen(fd, 32) == 0 else {
                Darwin.close(fd)
                throw XCTSkip("bind/listen failed")
            }
            var len = socklen_t(MemoryLayout<sockaddr_in>.size)
            _ = withUnsafeMutablePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    getsockname(fd, $0, &len)
                }
            }
            self.listenFd = fd
            self.port = UInt16(bigEndian: addr.sin_port)

            queue.async { [weak self] in
                while let self, !self.isStopped {
                    var clientAddr = sockaddr_in()
                    var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
                    let client = withUnsafeMutablePointer(to: &clientAddr) {
                        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                            Darwin.accept(fd, $0, &clientLen)
                        }
                    }
                    if client < 0 { break }
                    self.queue.async {
                        defer { Darwin.close(client) }
                        guard let req = Self.readRequest(client) else { return }
                        Self.writeResponse(client, handler(req))
                    }
                }
            }
        }

        private var isStopped: Bool {
            stopLock.lock()
            defer { stopLock.unlock() }
            return stopped
        }

        func stop() {
            stopLock.lock()
            let already = stopped
            stopped = true
            stopLock.unlock()
            guard !already else { return }
            Darwin.shutdown(listenFd, SHUT_RDWR)
            Darwin.close(listenFd)
        }

        deinit { stop() }

        private static func readRequest(_ fd: Int32) -> Request? {
            var raw = Data()
            var buf = [UInt8](repeating: 0, count: 4096)
            var headerEnd: Int? = nil
            var contentLength = 0
            let sep = Data("\r\n\r\n".utf8)
            while true {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { break }
                raw.append(contentsOf: buf[0..<n])
                if headerEnd == nil, let range = raw.range(of: sep) {
                    headerEnd = range.upperBound
                    let headerText = String(data: raw[..<range.lowerBound], encoding: .utf8) ?? ""
                    for line in headerText.split(separator: "\r\n") where line.lowercased().hasPrefix("content-length:") {
                        contentLength = Int(line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) ?? 0
                    }
                }
                if let end = headerEnd, raw.count - end >= contentLength { break }
            }
            guard let end = headerEnd else { return nil }
            let headerText = String(data: raw[..<(end - 4)], encoding: .utf8) ?? ""
            let parts = (headerText.split(separator: "\r\n").first ?? "").split(separator: " ")
            guard parts.count >= 2 else { return nil }
            return Request(method: String(parts[0]), path: String(parts[1]), body: Data(raw[end..<min(raw.count, end + contentLength)]))
        }

        private static func writeResponse(_ fd: Int32, _ resp: Response) {
            let head = "HTTP/1.1 \(resp.status) Status\r\nContent-Type: \(resp.contentType)\r\nContent-Length: \(resp.body.count)\r\nConnection: close\r\n\r\n"
            var wire = Data(head.utf8)
            wire.append(resp.body)
            wire.withUnsafeBytes { ptr in
                guard let base = ptr.baseAddress else { return }
                var sent = 0
                while sent < wire.count {
                    let n = Darwin.send(fd, base.advanced(by: sent), wire.count - sent, 0)
                    if n <= 0 { break }
                    sent += n
                }
            }
        }
    }

    @MainActor
    private func waitUntil(timeout: TimeInterval = 5.0, _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(15))
        }
        return condition()
    }

    private func writeTinyPNG(to url: URL) throws {
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: 8, pixelsHigh: 8,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
        )!
        try XCTUnwrap(rep.representation(using: .png, properties: [:])).write(to: url)
    }

    // MARK: - Typed memory error classification

    func testClassifiesTypedMemoryErrorsOnly() {
        let httpOOM400 = APIError.fromHTTP(
            code: 400,
            body: Data(#"{"error":{"message":"canvas does not fit","type":"out_of_memory"}}"#.utf8)
        )
        let httpOOM503 = APIError.fromHTTP(
            code: 503,
            body: Data(#"{"error":{"message":"Not enough free memory","type":"out_of_memory"}}"#.utf8)
        )
        let httpInsufficient = APIError.fromHTTP(
            code: 503,
            body: Data(#"{"error":{"message":"no headroom","type":"insufficient_memory"}}"#.utf8)
        )
        let sseOOM = MediaGenError.server("generation failed", code: "out_of_memory")

        XCTAssertTrue(MediaErrorNotice.isMemoryError(httpOOM400))
        XCTAssertTrue(MediaErrorNotice.isMemoryError(httpOOM503))
        XCTAssertTrue(MediaErrorNotice.isMemoryError(httpInsufficient))
        XCTAssertTrue(MediaErrorNotice.isMemoryError(sseOOM))
        if case let APIError.badStatus(code, detail, errorType) = httpOOM400 {
            XCTAssertEqual(code, 400)
            XCTAssertEqual(detail, "canvas does not fit")
            XCTAssertEqual(errorType, "out_of_memory")
        } else {
            XCTFail("expected APIError.badStatus")
        }

        // Non-memory typed errors and untyped prose mentioning memory must NOT match.
        let nonMemory: [Error] = [
            APIError.fromHTTP(code: 400, body: Data(#"{"error":{"message":"invalid JSON","type":"invalid_request_error"}}"#.utf8)),
            APIError.fromHTTP(code: 503, body: Data(#"{"error":{"message":"GPU context lost","type":"gpu_context_lost"}}"#.utf8)),
            APIError.fromHTTP(code: 503, body: Data(#"{"error":{"message":"GPU timed out","type":"gpu_timeout"}}"#.utf8)),
            APIError.badStatus(code: 400, detail: "2048x2048 needs ~19.1 GB but 13.5 GB is available"),
            MediaGenError.server("out of memory"),
            MediaGenError.server("generation failed", code: "server_error"),
        ]
        for err in nonMemory {
            XCTAssertFalse(MediaErrorNotice.isMemoryError(err), "unexpected memory match for \(err)")
        }
    }

    // MARK: - Resolution & display copy

    func testResolveFiltersSortsAndFormatsOtherLocalModels() {
        let raw = "HTTP 400 from mlx-serve: canvas does not fit"
        let embed = makeModel(name: "bge-small-en", loaded: true, bytesResident: 50_000_000)
        let small = makeModel(name: "Qwen3-0.6B-4bit", loaded: true, bytesResident: 500 * 1_048_576)
        let chat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_609_365_913)
        let image = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")
        let selfByRepo = makeModel(name: "ddalcu/MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByBase = makeModel(name: "MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByAlias = makeModel(name: "custom-alias", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let unloaded = makeModel(name: "Gemma-4-12B-4bit", loaded: false, bytesResident: 0)
        let lan = makeModel(name: "Qwen4@studio", loaded: true, bytesResident: 17_000_000_000, lanPeer: "studio")
        let provider = makeModel(name: "gpt-5@openai", loaded: true, bytesResident: 0, provider: "openai")

        let multi = MediaErrorNotice.resolve(
            message: raw,
            isMemoryFailure: true,
            models: [embed, small, image, chat, selfByRepo, selfByBase, selfByAlias, unloaded, lan, provider],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: "custom-alias",
            isRemote: false
        )
        XCTAssertTrue(multi.isMemoryFailure)
        XCTAssertTrue(multi.canUnloadAndRetry)
        XCTAssertEqual(multi.otherModelIds, [chat.name, image.name, small.name, embed.name])
        XCTAssertTrue(multi.displayMessage.contains("\(ModelDisplayName.pretty(chat.name)) (16.4 GB)"), multi.displayMessage)
        XCTAssertTrue(multi.displayMessage.contains("\(ModelDisplayName.pretty(image.name)) (5.8 GB)"), multi.displayMessage)
        XCTAssertTrue(multi.displayMessage.contains("\(ModelDisplayName.pretty(small.name)) (500 MB)"), multi.displayMessage)
        XCTAssertFalse(multi.displayMessage.contains("\(ModelDisplayName.pretty(embed.name)) ("), multi.displayMessage)

        let single = MediaErrorNotice.resolve(
            message: raw, isMemoryFailure: true, models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit", requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil, isRemote: false
        )
        XCTAssertTrue(single.displayMessage.contains("currently loaded in memory"))

        // Plain OOM (no other models), remote OOM, and non-memory error keep verbatim copy without retry button.
        let plainOOM = MediaErrorNotice.resolve(
            message: raw, isMemoryFailure: true, models: [],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit", requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil, isRemote: false
        )
        XCTAssertTrue(plainOOM.isMemoryFailure)
        XCTAssertFalse(plainOOM.canUnloadAndRetry)
        XCTAssertEqual(plainOOM.displayMessage, raw)

        let remoteOOM = MediaErrorNotice.resolve(
            message: raw, isMemoryFailure: true, models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit", requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil, isRemote: true
        )
        XCTAssertTrue(remoteOOM.isMemoryFailure)
        XCTAssertFalse(remoteOOM.canUnloadAndRetry)
        XCTAssertEqual(remoteOOM.displayMessage, raw)

        let nonMem = MediaErrorNotice.resolve(
            message: raw, isMemoryFailure: false, models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit", requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil, isRemote: false
        )
        XCTAssertFalse(nonMem.isMemoryFailure)
        XCTAssertFalse(nonMem.canUnloadAndRetry)
    }

    // MARK: - unloadModels outcomes

    @MainActor
    func testUnloadModelsTriesEveryModelReports409sFailuresAndCancellation() async {
        // Success path.
        var unloaded: [String] = []
        let ok = await MediaErrorNotice.unloadModels(["m1", "m2"]) { unloaded.append($0) }
        XCTAssertEqual(ok, .completed)
        XCTAssertEqual(unloaded, ["m1", "m2"])

        // 409 on busy models does not stop unloading other idle models; all 409s are reported.
        var attemptedBusy: [String] = []
        let skipped = await MediaErrorNotice.unloadModels(["busy-a", "idle-b", "busy-c"]) { id in
            attemptedBusy.append(id)
            if id.hasPrefix("busy-") {
                throw APIError.badStatus(code: 409, detail: "Model is currently serving a request", errorType: "model_busy")
            }
        }
        XCTAssertEqual(attemptedBusy, ["busy-a", "idle-b", "busy-c"])
        XCTAssertEqual(skipped, .skippedBusy(["busy-a", "busy-c"]))
        XCTAssertTrue(MediaErrorNotice.busyUnloadMessage(busyIds: ["busy-a"]).contains("currently serving a request"))
        XCTAssertTrue(MediaErrorNotice.busyUnloadMessage(busyIds: ["busy-a", "busy-c"]).contains("currently serving requests"))

        // Partial non-409 failure reports failed ids and detail (with empty-detail fallback).
        let failed = await MediaErrorNotice.unloadModels(["m1", "m2", "m3"]) { id in
            if id == "m2" { throw FakeUnloadError(detail: "HTTP 500 from mlx-serve: unload failed") }
        }
        XCTAssertEqual(failed, .failed(failedIds: ["m2"], detail: "HTTP 500 from mlx-serve: unload failed"))
        XCTAssertTrue(MediaErrorNotice.unloadFailureMessage(failedIds: ["m2"], detail: "boom").contains("boom"))
        XCTAssertFalse(MediaErrorNotice.unloadFailureMessage(failedIds: ["m2"], detail: "   ").contains(":"))

        // Cancellation stops immediately.
        var cancelledCalls: [String] = []
        let c1 = await MediaErrorNotice.unloadModels(["m1", "m2"]) { id in
            cancelledCalls.append(id)
            throw CancellationError()
        }
        XCTAssertEqual(c1, .cancelled)
        XCTAssertEqual(cancelledCalls, ["m1"])

        let c2 = await MediaErrorNotice.unloadModels(["m1", "m2"]) { _ in throw URLError(.cancelled) }
        XCTAssertEqual(c2, .cancelled)

        let preCancelled = Task {
            await MediaErrorNotice.unloadModels(["m1"]) { _ in XCTFail("must not unload when already cancelled") }
        }
        preCancelled.cancel()
        let c3 = await preCancelled.value
        XCTAssertEqual(c3, .cancelled)
    }

    // MARK: - Real HTTP service retry paths

    @MainActor
    func testImageServiceRetriesOnTypedHttpAndSseOOMAndReports409() async throws {
        let lock = NSLock()
        var imageRequests: [[String: Any]] = []
        var unloadBodies: [[String: Any]] = []
        var unloadReturns409 = false
        var failMode = "http"

        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                return .json(["model": ["id": "stub-image-model", "loaded": true, "meta": ["architecture": "flux"]]])
            case "/v1/models":
                return .json(["data": [
                    ["id": "chat-a", "loaded": true, "bytes_resident": 17_000_000_000, "capabilities": ["chat"], "meta": [:]],
                ]])
            case "/v1/unload-model":
                let returns409: Bool = lock.withLock {
                    if let body = req.jsonBody { unloadBodies.append(body) }
                    return unloadReturns409
                }
                if returns409 {
                    return .json(409, ["error": ["type": "model_busy", "message": "Model is currently serving a request"]])
                }
                return .json(["model": ["id": "chat-a", "loaded": false]])
            case "/v1/images/generations":
                let (callNum, mode): (Int, String) = lock.withLock {
                    if let body = req.jsonBody { imageRequests.append(body) }
                    return (imageRequests.count, failMode)
                }
                if callNum == 1 {
                    if mode == "sse" {
                        return .sse([["type": "error", "code": "out_of_memory", "message": "GPU ran out of memory"]])
                    }
                    return .json(400, ["error": ["type": "out_of_memory", "message": "canvas does not fit"]])
                }
                return .json(400, ["error": ["type": "invalid_request_error", "message": "retry-reached-sentinel"]])
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("img-retry-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let server = ServerManager(resolveModelDir: { _ in "/tmp/stub-image-model" })
        server.status = .running
        server.port = stub.port
        let service = ImageGenService(imagesRoot: tmpDir.path)

        var model = ImageModelPreset.all.first!
        model.repo = "test-org/stub-image-model"
        let req = ImageGenRequest(model: model, prompt: "a red lighthouse", seed: 7, width: 1024, height: 1024, steps: 6, keepResident: true)

        // HTTP 400 typed out_of_memory -> unload with if_idle: true -> replays prompt & seed.
        service.generate(req, server: server)
        let firstFailed = await waitUntil { if case .failed = service.phase { return true }; return false }
        XCTAssertTrue(firstFailed)
        guard case .failed(let notice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["chat-a"])

        service.unloadOtherModelsAndRetry(server: server)
        let retried = await waitUntil {
            if case .failed(let n) = service.phase, n.rawMessage.contains("retry-reached-sentinel") { return true }
            return false
        }
        XCTAssertTrue(retried)
        XCTAssertEqual(unloadBodies.count, 1)
        XCTAssertEqual(unloadBodies.first?["model"] as? String, "chat-a")
        XCTAssertEqual(unloadBodies.first?["if_idle"] as? Bool, true)
        XCTAssertEqual(imageRequests.count, 2)
        XCTAssertEqual(imageRequests[1]["prompt"] as? String, "a red lighthouse")
        XCTAssertEqual(imageRequests[1]["seed"] as? Int, 7)

        // SSE typed out_of_memory + 409 busy refusal aborts retry and surfaces busy copy.
        lock.withLock {
            imageRequests.removeAll()
            unloadBodies.removeAll()
            failMode = "sse"
            unloadReturns409 = true
        }
        service.generate(req, server: server)
        let sseFailed = await waitUntil {
            if case .failed(let n) = service.phase, n.canUnloadAndRetry { return true }
            return false
        }
        XCTAssertTrue(sseFailed)
        service.unloadOtherModelsAndRetry(server: server)
        let busyReported = await waitUntil {
            if case .failed(let n) = service.phase, n.rawMessage.contains("currently serving a request") { return true }
            return false
        }
        XCTAssertTrue(busyReported)
        XCTAssertEqual(imageRequests.count, 1)
    }

    @MainActor
    func testVideoServiceSingleStoryboardAndRenderAcrossOOMPaths() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("vid-retry-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let joinPNG = tmpDir.appendingPathComponent("join.png")
        try writeTinyPNG(to: joinPNG)

        let lock = NSLock()
        var videoRequests: [[String: Any]] = []
        var unloadBodies: [[String: Any]] = []
        var delayFirstCall = false
        var acrossMode: String? = nil

        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                return .json(["model": ["id": "stub-video-model", "loaded": true, "meta": ["architecture": "minimax_h3"]]])
            case "/v1/models":
                return .json(["data": [
                    ["id": "chat-a", "loaded": true, "bytes_resident": 17_000_000_000, "capabilities": ["chat"], "meta": [:]],
                ]])
            case "/v1/unload-model":
                lock.withLock { if let body = req.jsonBody { unloadBodies.append(body) } }
                return .json(["model": ["id": "chat-a", "loaded": false]])
            case "/v1/video/generations":
                let (callNum, shouldDelay, mode): (Int, Bool, String?) = lock.withLock {
                    if let body = req.jsonBody { videoRequests.append(body) }
                    return (videoRequests.count, delayFirstCall && videoRequests.count == 1, acrossMode)
                }
                if let mode {
                    let isRemote = (req.jsonBody?["model"] as? String) == "h3@studio"
                    if mode == "remoteOOM" {
                        if !isRemote { return .json(500, ["error": ["message": "local transient error"]]) }
                        Thread.sleep(forTimeInterval: 0.08)
                        return .json(400, ["error": ["type": "out_of_memory", "message": "remote peer OOM"]])
                    } else {
                        if isRemote { return .json(500, ["error": ["message": "remote peer disconnected"]]) }
                        Thread.sleep(forTimeInterval: 0.08)
                        return .json(400, ["error": ["type": "out_of_memory", "message": "local OOM"]])
                    }
                }
                if shouldDelay { Thread.sleep(forTimeInterval: 0.15) }
                if callNum == 1 {
                    return .json(400, ["error": ["type": "out_of_memory", "message": "canvas does not fit"]])
                }
                return .json(400, ["error": ["type": "invalid_request_error", "message": "video-retry-reached"]])
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let server = ServerManager(resolveModelDir: { _ in "/tmp/stub-video-model" })
        server.status = .running
        server.port = stub.port
        let service = VideoGenService(videosRoot: tmpDir.path)

        var model = VideoModelPreset.all.first!
        model.repo = "test-org/stub-video-model"
        let validReq = VideoGenRequest(
            model: model, prompt: "waves crashing on rocks", seed: 42,
            width: 768, height: 512, numFrames: 25, fps: 24,
            mode: .oneStage, steps: 8, cfgScale: 3.0, stgScale: 1.0, keepResident: true
        )
        var emptyReq = validReq
        emptyReq.prompt = ""

        // Single run: invalid call while in-flight must NOT overwrite lastTarget.
        lock.withLock { delayFirstCall = true }
        service.generate(validReq, server: server)
        service.generate(emptyReq, server: server)
        let singleOOM = await waitUntil { if case .failed(let n) = service.phase, n.canUnloadAndRetry { return true }; return false }
        XCTAssertTrue(singleOOM)
        service.unloadOtherModelsAndRetry(server: server)
        let singleRetried = await waitUntil { if case .failed(let n) = service.phase, n.rawMessage.contains("video-retry-reached") { return true }; return false }
        XCTAssertTrue(singleRetried)
        XCTAssertEqual(unloadBodies.first?["if_idle"] as? Bool, true)
        XCTAssertEqual(videoRequests.count, 2)
        XCTAssertEqual(videoRequests[1]["prompt"] as? String, "waves crashing on rocks")

        // Storyboard run: invalid call while in-flight must NOT overwrite lastTarget; retry replays storyboard.
        lock.withLock { videoRequests.removeAll(); unloadBodies.removeAll(); delayFirstCall = true }
        let shots: [(prompt: String, frames: Int, endFrame: String?, machine: String?)] = [
            ("Shot one sunrise", 25, nil, nil),
            ("Shot two sunset", 33, nil, nil),
        ]
        service.generateStoryboard(validReq, shots: shots, peers: [], server: server)
        service.generateStoryboard(validReq, shots: [("", 25, nil, nil)], peers: [], server: server)
        let boardOOM = await waitUntil { if case .failed(let n) = service.phase, n.canUnloadAndRetry { return true }; return false }
        XCTAssertTrue(boardOOM)
        service.unloadOtherModelsAndRetry(server: server)
        let boardRetried = await waitUntil { if case .failed(let n) = service.phase, n.rawMessage.contains("video-retry-reached") { return true }; return false }
        XCTAssertTrue(boardRetried)
        XCTAssertEqual(videoRequests.count, 2)
        XCTAssertEqual(videoRequests[1]["prompt"] as? String, "Shot one sunrise")

        // renderAcross: remote OOM after local dropout suppresses local unload; local OOM after remote dropout offers it.
        let acrossShots: [(prompt: String, frames: Int, endFrame: String?, machine: String?)] = [
            ("Shot 1", 25, joinPNG.path, nil),
            ("Shot 2", 25, nil, nil),
        ]
        let peers = [RenderDevice(modelId: "h3@studio", peer: "studio")]

        lock.withLock { acrossMode = "remoteOOM" }
        service.generateStoryboard(validReq, shots: acrossShots, peers: peers, server: server)
        let remoteDone = await waitUntil { if case .failed = service.phase { return true }; return false }
        XCTAssertTrue(remoteDone)
        guard case .failed(let remoteNotice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(remoteNotice.isMemoryFailure)
        XCTAssertFalse(remoteNotice.canUnloadAndRetry)

        lock.withLock { acrossMode = "localOOM" }
        service.generateStoryboard(validReq, shots: acrossShots, peers: peers, server: server)
        let localDone = await waitUntil { if case .failed = service.phase { return true }; return false }
        XCTAssertTrue(localDone)
        guard case .failed(let localNotice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(localNotice.isMemoryFailure)
        XCTAssertTrue(localNotice.canUnloadAndRetry)
        XCTAssertEqual(localNotice.otherModelIds, ["chat-a"])
    }

    /// A config-only copy of a speech pack in the first root shadows only the
    /// repo resolver: the complete copy in a later root is what the voice check
    /// and the load request must both use.
    @MainActor
    func testSpeechLoadRequestUsesTheCompleteRootNotTheConfigOnlyShadow() async throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("speech-roots-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: base) }
        let shadowRoot = base.appendingPathComponent("shadow")
        let fullRoot = base.appendingPathComponent("full")
        let preset = AudioModelPreset.qwen3TTS06B8bit
        let shadowDir = shadowRoot.appendingPathComponent(preset.repo)
        let fullDir = fullRoot.appendingPathComponent(preset.repo)
        try fm.createDirectory(at: shadowDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: fullDir.appendingPathComponent("speech_tokenizer"),
                               withIntermediateDirectories: true)
        let config = Data(#"{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}"#.utf8)
        let fullConfig = Data(#"{"model_type":"qwen3_tts"}"#.utf8)
        try config.write(to: shadowDir.appendingPathComponent("config.json"))
        try fullConfig.write(to: fullDir.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: fullDir.appendingPathComponent("model.safetensors"))
        try Data("weights".utf8).write(to: fullDir.appendingPathComponent("speech_tokenizer/model.safetensors"))

        let roots = [shadowRoot.path, fullRoot.path]
        XCTAssertEqual(ServerManager.resolveModelDir(repo: preset.repo, roots: roots), shadowDir.path)
        XCTAssertEqual(VideoGenView.resolveSpeechPreset(roots: roots), preset)
        let request = AudioGenRequest(model: preset, text: "hello")
        let modelDir = AudioGenService.modelDir(for: request, roots: roots)
        XCTAssertEqual(modelDir, fullDir.path)

        let lock = NSLock()
        var loadBodies: [[String: Any]] = []
        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                lock.withLock { if let body = req.jsonBody { loadBodies.append(body) } }
                return .json(["model": ["id": fullDir.path, "loaded": true,
                                          "meta": ["architecture": "qwen3_tts"]]])
            case "/v1/models":
                return .json(["data": []])
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }
        let server = ServerManager(resolveModelDir: { _ in shadowDir.path })
        server.status = .running
        server.port = stub.port
        _ = try await server.prepareGenModel(lanModelId: nil, repo: preset.repo, modelDir: modelDir)
        XCTAssertEqual(loadBodies.first?["model"] as? String, fullDir.path)
    }
}
