import AppKit
import Foundation
import XCTest
@testable import MLXCore

/// Classifies media-generation memory failures against the server's live loaded
/// models so the Image and Video panes offer one-click unload + retry only when
/// another idle local model actually occupies memory.
final class MediaErrorNoticeTests: XCTestCase {

    private func makeModel(
        name: String,
        loaded: Bool = true,
        bytesResident: UInt64 = 0,
        modality: String? = nil,
        capabilities: [String] = [],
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
            capabilities: capabilities,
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

    /// Minimal loopback HTTP/1.1 stub server on `127.0.0.1:0` so service retry
    /// and unload flows exercise real `ServerManager` + `APIClient` + `URLSession`
    /// traffic without spawning `mlx-serve` or touching user model folders.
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
            static func json(_ obj: Any) -> Response {
                json(200, obj)
            }
            static func json(_ status: Int, _ obj: Any) -> Response {
                let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.withoutEscapingSlashes])) ?? Data("{}".utf8)
                return Response(status: status, contentType: "application/json", body: data)
            }
            static func text(_ status: Int, _ text: String) -> Response {
                Response(status: status, contentType: "text/plain", body: Data(text.utf8))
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
                        let resp = handler(req)
                        Self.writeResponse(client, resp)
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
                    for line in headerText.split(separator: "\r\n") {
                        let lower = line.lowercased()
                        if lower.hasPrefix("content-length:") {
                            let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                            contentLength = Int(val) ?? 0
                        }
                    }
                }
                if let end = headerEnd, raw.count - end >= contentLength {
                    break
                }
            }
            guard let end = headerEnd else { return nil }
            let headerText = String(data: raw[..<(end - 4)], encoding: .utf8) ?? ""
            let firstLine = headerText.split(separator: "\r\n").first ?? ""
            let parts = firstLine.split(separator: " ")
            guard parts.count >= 2 else { return nil }
            let method = String(parts[0])
            let path = String(parts[1])
            let body = raw[end..<min(raw.count, end + contentLength)]
            return Request(method: method, path: path, body: Data(body))
        }

        private static func writeResponse(_ fd: Int32, _ resp: Response) {
            let reason: String
            switch resp.status {
            case 200: reason = "OK"
            case 400: reason = "Bad Request"
            case 409: reason = "Conflict"
            case 500: reason = "Internal Server Error"
            case 503: reason = "Service Unavailable"
            default: reason = "Status"
            }
            var head = "HTTP/1.1 \(resp.status) \(reason)\r\n"
            head += "Content-Type: \(resp.contentType)\r\n"
            head += "Content-Length: \(resp.body.count)\r\n"
            head += "Connection: close\r\n\r\n"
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
            bitmapDataPlanes: nil,
            pixelsWide: 8,
            pixelsHigh: 8,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        )!
        let data = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        try data.write(to: url)
    }

    // MARK: - Memory failure classification

    func testRecognizesMemoryRefusalMessages() {
        let messages = [
            "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB (16.6 GB DiT + 3.9 GB for 7932 sequence rows) but 12.5 GB is available: use a smaller size, a lower 'min_generation_area' or fewer references",
            "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references",
            "HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB (16.6 GB DiT + 8.4 GB for 12000 sequence rows) but 12.5 GB is available: use a smaller canvas or fewer frames",
            "HTTP 400 from mlx-serve: the 'init_video' encode needs ~10.2 GB (the video VAE and its 256-px tile passes) but 4.0 GB is available",
            "Shot 1 of 3: HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB (16.6 GB DiT + 8.4 GB for 12000 sequence rows) but 12.5 GB is available: use a smaller canvas or fewer frames",
            "HTTP 400 from mlx-serve: 2048x1024 needs ~3.0 GB of GPU memory but 1.0 GB is free: shrink 'size' or unload another model",
            "HTTP 400 from mlx-serve: this canvas needs more GPU memory than is free: shrink 'size'",
            "HTTP 400 from mlx-serve: this edit's working set (references + target) needs more GPU memory than is free — lower 'ref_resolution' or the reference count, or shrink 'size'",
            "HTTP 503 from mlx-serve: Not enough memory to load model: it would exceed the resident-model budget and no loaded model can be evicted.",
            #"HTTP 503 from mlx-serve: {"error":{"message":"Not enough free memory to load model: weights + warmup headroom exceed what is currently available.","type":"out_of_memory"}}"#,
            "out of memory",
            "HTTP 500 from mlx-serve: Model load failed: OutOfMemory",
            "[METAL] Command buffer execution failed: Insufficient Memory. at array.cpp:352",
        ]
        for msg in messages {
            XCTAssertTrue(MediaErrorNotice.isMemoryFailure(msg), "missed memory error: \(msg)")
        }
    }

    func testIgnoresNonMemoryErrors() {
        let messages = [
            "Prompt is empty.",
            "Model ddalcu/MiniMax-H3-Image-4bit is not downloaded. Download it first.",
            "HTTP 400 from mlx-serve: could not decode reference 1 (PNG/JPEG/WebP supported)",
            "HTTP 400 from mlx-serve: this pack is a distilled student that runs exactly 6 steps — omit 'steps' or send 6",
            "HTTP 400 from mlx-serve: invalid JSON body",
            "HTTP 503 from mlx-serve: The GPU context was lost (a CUDA kernel faulted, or Metal stopped taking this process's work after GPU errors) and every GPU call now fails. Restart the server; the server log names the first error.",
            "HTTP 503 from mlx-serve: The GPU timed out while loading the model, as it can while macOS makes room in memory. Retry the request; the next one loads it again.",
            "Server returned no image data.",
            "HTTP 500 from mlx-serve: Failed to load model: FileNotFound",
        ]
        for msg in messages {
            XCTAssertFalse(MediaErrorNotice.isMemoryFailure(msg), "false positive on: \(msg)")
        }
    }

    func testPlainOOMStillMarksIsMemoryFailureWithoutOtherModels() {
        let raw = "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB but 12.5 GB is available"
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )
        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)

        let nonMem = MediaErrorNotice.plain("HTTP 400 from mlx-serve: invalid JSON body")
        XCTAssertFalse(nonMem.isMemoryFailure)
        XCTAssertFalse(nonMem.canUnloadAndRetry)
    }

    // MARK: - Resolution against live models

    func testSingleOtherLoadedModelProducesUnloadNotice() {
        let raw = "HTTP 400 from mlx-serve: a 3968x1056 canvas with 1 reference(s) needs ~20.5 GB (16.6 GB DiT + 3.9 GB for 7932 sequence rows) but 12.5 GB is available: use a smaller size, a lower 'min_generation_area' or fewer references"
        let chat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_609_365_913)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["Qwen3.8-27B-MLX-Serve-4bit"])
        XCTAssertEqual(notice.rawMessage, raw)
        let prettyChat = ModelDisplayName.pretty(chat.name)
        XCTAssertTrue(notice.displayMessage.contains("\(prettyChat) (16.4 GB)"), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains("currently loaded in memory"))
    }

    func testMultipleOtherLoadedModelsOfAnyKindAreSortedLargestFirst() {
        let raw = "HTTP 400 from mlx-serve: 1280x720 x 124 frames needs ~25.0 GB but 12.5 GB is available"
        let embed = makeModel(name: "bge-small-en", loaded: true, bytesResident: 134_217_728, modality: nil)
        let chat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_609_365_913)
        let image = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [embed, image, chat],
            requestedRepo: "ddalcu/MiniMax-H3-4bit",
            requestedDirBasename: "MiniMax-H3-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, [
            "Qwen3.8-27B-MLX-Serve-4bit",
            "FLUX.2-klein-9B-4bit",
            "bge-small-en",
        ])
        XCTAssertTrue(notice.displayMessage.contains("other models ("))
        let prettyChat = ModelDisplayName.pretty(chat.name)
        let prettyImage = ModelDisplayName.pretty(image.name)
        XCTAssertTrue(notice.displayMessage.contains("\(prettyChat) (16.4 GB), \(prettyImage) (5.8 GB)"), notice.displayMessage)
    }

    func testExcludesRequestedModelWhenStillResident() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let selfByRepo = makeModel(name: "ddalcu/MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByBase = makeModel(name: "MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByPath = makeModel(name: "/models/MiniMax-H3-Image-4bit", loaded: true, bytesResident: 17_000_000_000, modality: "image")
        let selfByLoadedId = makeModel(name: "custom-alias", loaded: true, bytesResident: 17_000_000_000, modality: "image")

        for candidate in [selfByRepo, selfByBase, selfByPath, selfByLoadedId] {
            let notice = MediaErrorNotice.resolve(
                message: raw,
                models: [candidate],
                requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
                requestedDirBasename: "MiniMax-H3-Image-4bit",
                loadedModelId: candidate.name == "custom-alias" ? "custom-alias" : nil,
                isRemote: false,
                servingStatus: .models([])
            )
            XCTAssertTrue(notice.isMemoryFailure)
            XCTAssertFalse(notice.canUnloadAndRetry, "must not treat requested model \(candidate.name) as another model")
            XCTAssertEqual(notice.displayMessage, raw)
        }
    }

    func testIgnoresUnloadedStubsAndRemoteModels() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let unloaded = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: false, bytesResident: 0)
        let lan = makeModel(name: "Qwen3.8-27B@studio", loaded: true, bytesResident: 17_000_000_000, lanPeer: "studio")
        let provider = makeModel(name: "gpt-5@openai", loaded: true, bytesResident: 0, provider: "openai")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [unloaded, lan, provider],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testRemoteGenerationDoesNotOfferLocalUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory: use a smaller size or fewer references"
        let localChat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_000_000_000)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [localChat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: true,
            servingStatus: .models([])
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testNonMemoryFailureKeepsVerbatimMessageEvenWhenOtherModelsAreLoaded() {
        let raw = "HTTP 400 from mlx-serve: could not decode reference 1 (PNG/JPEG/WebP supported)"
        let localChat = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 17_000_000_000)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [localChat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )

        XCTAssertFalse(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.displayMessage, raw)
    }

    func testOmitsSizeParentheticalWhenBytesResidentIsUnknownOrTiny() {
        let raw = "out of memory"
        let unknown = makeModel(name: "Qwen3.8-27B-MLX-Serve-4bit", loaded: true, bytesResident: 0)
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [unknown],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([])
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(unknown.name)), notice.displayMessage)
        XCTAssertFalse(notice.displayMessage.contains("GB"))
    }

    // MARK: - Serving-model protection & copy branches

    func testServingModelIsSkippedAndExplainedInsteadOfOfferedForUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models(["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.otherModels.isEmpty)
        XCTAssertEqual(notice.busyModels.map(\.id), ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        XCTAssertTrue(notice.displayMessage.contains("currently serving a request"), notice.displayMessage)
    }

    func testMultipleBusyModelsProducePluralCopyStandaloneAndMixed() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chatA = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let chatB = makeModel(name: "ddalcu/Gemma-4-26B-4bit", loaded: true, bytesResident: 16_106_127_360, capabilities: ["chat"])
        let flux = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")

        let allBusyOnly = MediaErrorNotice.resolve(
            message: raw,
            models: [chatA, chatB],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([chatA.name, chatB.name])
        )
        XCTAssertFalse(allBusyOnly.canUnloadAndRetry)
        XCTAssertEqual(allBusyOnly.busyModels.map(\.id), [chatA.name, chatB.name])
        XCTAssertTrue(allBusyOnly.displayMessage.contains("other models ("), allBusyOnly.displayMessage)
        XCTAssertTrue(allBusyOnly.displayMessage.contains("are currently serving requests. Wait for them to finish"), allBusyOnly.displayMessage)

        let mixed = MediaErrorNotice.resolve(
            message: raw,
            models: [chatA, chatB, flux],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models([chatA.name, chatB.name])
        )
        XCTAssertTrue(mixed.canUnloadAndRetry)
        XCTAssertEqual(mixed.otherModelIds, [flux.name])
        XCTAssertEqual(mixed.busyModels.map(\.id), [chatA.name, chatB.name])
        XCTAssertTrue(mixed.displayMessage.contains("are currently serving requests and will not be unloaded."), mixed.displayMessage)
        XCTAssertTrue(mixed.displayMessage.contains(ModelDisplayName.pretty(chatA.name)), mixed.displayMessage)
        XCTAssertTrue(mixed.displayMessage.contains(ModelDisplayName.pretty(chatB.name)), mixed.displayMessage)
    }

    func testMixedServingAndIdleModelsOnlyOffersIdleModelForUnload() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let flux = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image")
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat, flux],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .models(["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        )

        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["FLUX.2-klein-9B-4bit"])
        XCTAssertEqual(notice.busyModels.map(\.id), ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"])
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(flux.name)), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains(ModelDisplayName.pretty(chat.name)), notice.displayMessage)
        XCTAssertTrue(notice.displayMessage.contains("is currently serving a request and will not be unloaded."), notice.displayMessage)
    }

    func testAllBusyAndLegacyServerBusySkipBothChatAndNonChatModels() {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let image = makeModel(name: "FLUX.2-klein-9B-4bit", loaded: true, bytesResident: 6_227_702_579, modality: "image", capabilities: ["image"])
        let embed = makeModel(name: "bge-small-en", loaded: true, bytesResident: 134_217_728, capabilities: ["embeddings"])
        let video = makeModel(name: "ltx-2.3-q4", loaded: true, bytesResident: 10_000_000_000, modality: "video", capabilities: ["video"])

        let legacySnap = ThroughputSnapshot.parse(["gauges": ["requests_running": 1]], at: 100)
        XCTAssertEqual(legacySnap.servingStatus, .allBusy)

        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat, image, embed, video],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: legacySnap.servingStatus
        )

        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.otherModels.isEmpty)
        XCTAssertEqual(Set(notice.busyModels.map(\.id)), [chat.name, image.name, embed.name, video.name])
    }

    func testUnknownServingStatusFailsClosedInResolveAndUnload() async {
        let raw = "HTTP 400 from mlx-serve: the canvas does not fit in memory"
        let chat = makeModel(name: "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", loaded: true, bytesResident: 39_055_081_177, capabilities: ["chat"])
        let notice = MediaErrorNotice.resolve(
            message: raw,
            models: [chat],
            requestedRepo: "ddalcu/MiniMax-H3-Image-4bit",
            requestedDirBasename: "MiniMax-H3-Image-4bit",
            loadedModelId: nil,
            isRemote: false,
            servingStatus: .unknown
        )

        XCTAssertTrue(notice.isMemoryFailure)
        XCTAssertFalse(notice.canUnloadAndRetry)
        XCTAssertTrue(notice.otherModels.isEmpty)
        XCTAssertTrue(notice.busyModels.isEmpty)
        XCTAssertEqual(notice.displayMessage, raw)

        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            [chat.name],
            serving: { .unknown },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(outcome, .servingStatusUnknown)
        XCTAssertTrue(attempted.isEmpty)
        XCTAssertTrue(MediaErrorNotice.unknownServingStatusMessage().contains("Couldn't verify"))
    }

    func testThroughputSnapshotDerivesConservativeServingStatus() {
        // Idle server -> .models([])
        let idle = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0],
            "sessions": [["model": "ddalcu/Gemma-4-12B-4bit", "phase": "cached"]],
        ], at: 100)
        XCTAssertFalse(idle.busy)
        XCTAssertEqual(idle.servingStatus, .models([]))

        // Active MLX sessions matching gauges (including 2 concurrent slots on one model) -> .models(...)
        let matched = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 3, "requests_waiting": 0, "requests_prefilling": 1],
            "sessions": [
                ["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"],
                ["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"],
                ["model": "ddalcu/Gemma-4-12B-4bit", "phase": "cached"],
                ["model": "ddalcu/Qwen3.8-27B-4bit", "phase": "prefill"],
            ],
        ], at: 100)
        XCTAssertTrue(matched.busy)
        XCTAssertEqual(matched.servingStatus, .models([
            "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit",
            "ddalcu/Qwen3.8-27B-4bit",
        ]))

        // Queued request (requests_waiting > 0) even with active MLX session -> .allBusy
        let waiting = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 1, "requests_waiting": 1, "requests_prefilling": 0],
            "sessions": [["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"]],
        ], at: 100)
        XCTAssertEqual(waiting.servingStatus, .allBusy)

        // Running request outside sessions[] (e.g. GGUF/ANE/offloaded) -> .allBusy
        let unaccountedRunning = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 2, "requests_waiting": 0, "requests_prefilling": 0],
            "sessions": [["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"]],
        ], at: 100)
        XCTAssertEqual(unaccountedRunning.servingStatus, .allBusy)

        // Prefilling request outside sessions[] (e.g. non-MLX engine prefill alongside MLX decode) -> .allBusy
        let unaccountedPrefill = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 1, "requests_waiting": 0, "requests_prefilling": 1],
            "sessions": [["model": "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "phase": "decode"]],
        ], at: 100)
        XCTAssertEqual(unaccountedPrefill.servingStatus, .allBusy)

        // Active session with missing/empty model name -> .allBusy
        let unnamedSession = ThroughputSnapshot.parse([
            "gauges": ["requests_running": 1, "requests_waiting": 0, "requests_prefilling": 0],
            "sessions": [["model": "", "phase": "decode"]],
        ], at: 100)
        XCTAssertEqual(unnamedSession.servingStatus, .allBusy)
    }

    // MARK: - unloadModels outcomes & TOCTOU protection

    func testUnloadModelsCompletesWhenAllIdsSucceed() async {
        var unloaded: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: { .models([]) },
            unload: { id in unloaded.append(id) }
        )
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(unloaded, ["m1", "m2"])
    }

    func testUnloadModelsReportsPartialFailureAndEmptyDetailCopy() async {
        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2", "m3"],
            serving: { .models([]) },
            unload: { id in
                attempted.append(id)
                if id == "m2" {
                    throw FakeUnloadError(detail: "HTTP 500 from mlx-serve: Model unload failed")
                }
            }
        )
        XCTAssertEqual(attempted, ["m1", "m2", "m3"])
        XCTAssertEqual(outcome, .failed(failedIds: ["m2"], detail: "HTTP 500 from mlx-serve: Model unload failed"))
        let withDetail = MediaErrorNotice.unloadFailureMessage(failedIds: ["m2"], detail: "HTTP 500 from mlx-serve: Model unload failed")
        XCTAssertTrue(withDetail.contains(ModelDisplayName.pretty("m2")), withDetail)
        XCTAssertTrue(withDetail.contains("HTTP 500"), withDetail)

        let noDetail = MediaErrorNotice.unloadFailureMessage(failedIds: ["m2"], detail: "   ")
        XCTAssertTrue(noDetail.contains(ModelDisplayName.pretty("m2")), noDetail)
        XCTAssertFalse(noDetail.contains(":"), noDetail)
    }

    @MainActor
    func testUnloadModelsStopsImmediatelyOnCancellation() async {
        var attempted: [String] = []
        let outcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2", "m3"],
            serving: { .models([]) },
            unload: { id in
                attempted.append(id)
                if id == "m1" { throw CancellationError() }
            }
        )
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertEqual(attempted, ["m1"])

        var attemptedURL: [String] = []
        let urlOutcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: { .models([]) },
            unload: { id in
                attemptedURL.append(id)
                throw URLError(.cancelled)
            }
        )
        XCTAssertEqual(urlOutcome, .cancelled)
        XCTAssertEqual(attemptedURL, ["m1"])

        let task = Task {
            await MediaErrorNotice.unloadModels(
                ["m1", "m2"],
                serving: { .models([]) },
                unload: { _ in
                    XCTFail("must not unload when task is already cancelled")
                }
            )
        }
        task.cancel()
        let cancelledOutcome = await task.value
        XCTAssertEqual(cancelledOutcome, .cancelled)
    }

    func testUnloadModelsRefusesUpfrontAndRechecksPerIterationAndOn409() async {
        // Upfront busy check refuses before unloading anything.
        var attempted: [String] = []
        let upfront = await MediaErrorNotice.unloadModels(
            ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit", "FLUX.2-klein-9B-4bit"],
            serving: { .models(["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"]) },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(upfront, .skippedBusy(["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"]))
        XCTAssertTrue(attempted.isEmpty)
        XCTAssertTrue(MediaErrorNotice.busyUnloadMessage(busyIds: ["ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"]).contains("currently serving a request"))

        // allBusy refuses every target.
        let allBusy = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: { .allBusy },
            unload: { id in attempted.append(id) }
        )
        XCTAssertEqual(allBusy, .skippedBusy(["m1", "m2"]))
        XCTAssertTrue(attempted.isEmpty)
        XCTAssertTrue(MediaErrorNotice.busyUnloadMessage(busyIds: ["m1", "m2"]).contains("currently serving requests"))

        // Per-iteration re-check: m2 becomes busy after m1 finishes unloading.
        var checks = 0
        var sequential: [String] = []
        let recheckOutcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: {
                checks += 1
                return checks == 1 ? .models([]) : .models(["m2"])
            },
            unload: { id in sequential.append(id) }
        )
        XCTAssertEqual(checks, 2)
        XCTAssertEqual(sequential, ["m1"])
        XCTAssertEqual(recheckOutcome, .skippedBusy(["m2"]))

        // Server-side 409 Conflict (atomic if_idle guard) maps to .skippedBusy([id]).
        var conflictAttempted: [String] = []
        let conflictOutcome = await MediaErrorNotice.unloadModels(
            ["m1", "m2"],
            serving: { .models([]) },
            unload: { id in
                conflictAttempted.append(id)
                if id == "m1" {
                    throw APIError.badStatus(code: 409, detail: "Model is currently serving a request")
                }
            }
        )
        XCTAssertEqual(conflictAttempted, ["m1"])
        XCTAssertEqual(conflictOutcome, .skippedBusy(["m1"]))
    }

    func testUnloadModelBodyIncludesIfIdleOnlyWhenRequested() {
        let regular = APIClient.unloadModelBody(id: "chat-a")
        XCTAssertEqual(regular["model"] as? String, "chat-a")
        XCTAssertNil(regular["if_idle"])

        let guarded = APIClient.unloadModelBody(id: "chat-a", ifIdle: true)
        XCTAssertEqual(guarded["model"] as? String, "chat-a")
        XCTAssertEqual(guarded["if_idle"] as? Bool, true)
    }

    // MARK: - Real HTTP unloadModels, ImageGenService & VideoGenService retry paths

    @MainActor
    func testUnloadModelsServerSendsIfIdleAndHandles503And409() async throws {
        let lock = NSLock()
        var metricsStatus = 200
        var unloadStatus = 200
        var unloadBodies: [[String: Any]] = []

        let stub = try StubHTTPServer { req in
            lock.lock()
            let mStatus = metricsStatus
            let uStatus = unloadStatus
            lock.unlock()
            switch req.path {
            case "/metrics.json":
                if mStatus != 200 { return .text(mStatus, "metrics disabled") }
                return .json(["gauges": ["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0], "sessions": []])
            case "/v1/unload-model":
                if let body = req.jsonBody {
                    lock.lock()
                    unloadBodies.append(body)
                    lock.unlock()
                }
                if uStatus == 409 {
                    return .json(409, ["error": ["type": "model_busy", "message": "Model is currently serving a request"]])
                }
                return .json(["model": ["id": "chat-a", "loaded": false]])
            case "/v1/models":
                return .json(["data": []])
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let server = ServerManager()
        server.status = .running
        server.port = stub.port

        let ok = await MediaErrorNotice.unloadModels(["chat-a"], server: server)
        XCTAssertEqual(ok, .completed)
        XCTAssertEqual(unloadBodies.count, 1)
        XCTAssertEqual(unloadBodies.first?["model"] as? String, "chat-a")
        XCTAssertEqual(unloadBodies.first?["if_idle"] as? Bool, true)

        // Metrics unavailable -> fail closed, no unload request sent.
        lock.withLock {
            metricsStatus = 503
            unloadBodies.removeAll()
        }
        let unknown = await MediaErrorNotice.unloadModels(["chat-a"], server: server)
        XCTAssertEqual(unknown, .servingStatusUnknown)
        XCTAssertTrue(unloadBodies.isEmpty)

        // Server returns 409 -> .skippedBusy(["chat-a"]).
        lock.withLock {
            metricsStatus = 200
            unloadStatus = 409
            unloadBodies.removeAll()
        }
        let busy = await MediaErrorNotice.unloadModels(["chat-a"], server: server)
        XCTAssertEqual(busy, .skippedBusy(["chat-a"]))
        XCTAssertEqual(unloadBodies.count, 1)
    }

    @MainActor
    func testImageServiceRealUnloadOtherModelsAndRetryReplaysOriginalRequest() async throws {
        let lock = NSLock()
        var imageRequests: [[String: Any]] = []
        var unloadBodies: [[String: Any]] = []

        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                return .json(["model": ["id": "stub-image-model", "loaded": true, "meta": ["architecture": "flux"]]])
            case "/v1/models":
                return .json(["data": [
                    ["id": "chat-a", "loaded": true, "bytes_resident": 17_000_000_000, "capabilities": ["chat"], "meta": [:]],
                ]])
            case "/metrics.json":
                return .json(["gauges": ["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0], "sessions": []])
            case "/v1/unload-model":
                if let body = req.jsonBody {
                    lock.lock()
                    unloadBodies.append(body)
                    lock.unlock()
                }
                return .json(["model": ["id": "chat-a", "loaded": false]])
            case "/v1/images/generations":
                var callNum = 0
                if let body = req.jsonBody {
                    lock.lock()
                    imageRequests.append(body)
                    callNum = imageRequests.count
                    lock.unlock()
                }
                if callNum == 1 {
                    return .text(400, "a 1024x1024 canvas needs ~19.1 GB but 13.5 GB is available")
                }
                return .text(400, "retry-reached-sentinel")
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("img-retry-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let server = ServerManager()
        server.status = .running
        server.port = stub.port
        server.resolveModelDir = { _ in "/tmp/stub-image-model" }

        let service = ImageGenService()
        service.outputPathMaker = { _ in tmpDir.appendingPathComponent("out.png").path }

        // No-op when idle.
        service.unloadOtherModelsAndRetry(server: server)
        XCTAssertEqual(service.phase, .idle)
        XCTAssertTrue(unloadBodies.isEmpty)

        var model = ImageModelPreset.all.first!
        model.repo = "test-org/stub-image-model"
        let req = ImageGenRequest(
            model: model,
            prompt: "a red lighthouse",
            seed: 7,
            width: 1024,
            height: 1024,
            steps: 6,
            keepResident: true
        )

        service.generate(req, server: server)
        let firstFailed = await waitUntil {
            if case .failed = service.phase { return true }
            return false
        }
        XCTAssertTrue(firstFailed)
        guard case .failed(let notice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(notice.canUnloadAndRetry)
        XCTAssertEqual(notice.otherModelIds, ["chat-a"])

        // Real retry: unloads chat-a with if_idle=true, then replays /v1/images/generations with same prompt & seed.
        service.unloadOtherModelsAndRetry(server: server)
        let retrySettled = await waitUntil {
            if case .failed(let n) = service.phase, n.rawMessage.contains("retry-reached-sentinel") { return true }
            return false
        }
        XCTAssertTrue(retrySettled)
        XCTAssertEqual(unloadBodies.count, 1)
        XCTAssertEqual(unloadBodies.first?["model"] as? String, "chat-a")
        XCTAssertEqual(unloadBodies.first?["if_idle"] as? Bool, true)
        XCTAssertEqual(imageRequests.count, 2)
        XCTAssertEqual(imageRequests[1]["prompt"] as? String, "a red lighthouse")
        XCTAssertEqual(imageRequests[1]["seed"] as? Int, 7)

        // Non-retryable failure is a no-op.
        let prevUnloads = unloadBodies.count
        service.unloadOtherModelsAndRetry(server: server)
        XCTAssertEqual(unloadBodies.count, prevUnloads)
    }

    @MainActor
    func testVideoServiceRealRetrySingleAndStoryboardAndInvalidCallDoesNotClobberLastTarget() async throws {
        let lock = NSLock()
        var videoRequests: [[String: Any]] = []
        var unloadBodies: [[String: Any]] = []
        var delayFirstCall = false

        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                return .json(["model": ["id": "stub-video-model", "loaded": true, "meta": ["architecture": "ltx"]]])
            case "/v1/models":
                return .json(["data": [
                    ["id": "chat-a", "loaded": true, "bytes_resident": 17_000_000_000, "capabilities": ["chat"], "meta": [:]],
                ]])
            case "/metrics.json":
                return .json(["gauges": ["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0], "sessions": []])
            case "/v1/unload-model":
                if let body = req.jsonBody {
                    lock.lock()
                    unloadBodies.append(body)
                    lock.unlock()
                }
                return .json(["model": ["id": "chat-a", "loaded": false]])
            case "/v1/video/generations":
                var callNum = 0
                var shouldDelay = false
                if let body = req.jsonBody {
                    lock.lock()
                    videoRequests.append(body)
                    callNum = videoRequests.count
                    shouldDelay = delayFirstCall && callNum == 1
                    lock.unlock()
                }
                if shouldDelay {
                    Thread.sleep(forTimeInterval: 0.15)
                }
                if callNum == 1 {
                    return .text(400, "1280x720 x 124 frames needs ~25.0 GB but 12.5 GB is available")
                }
                return .text(400, "video-retry-reached")
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("vid-retry-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let server = ServerManager()
        server.status = .running
        server.port = stub.port
        server.resolveModelDir = { _ in "/tmp/stub-video-model" }

        let service = VideoGenService()
        service.outputPathMaker = { _ in tmpDir.appendingPathComponent("out-\(UUID().uuidString).mp4").path }

        var model = VideoModelPreset.all.first!
        model.repo = "test-org/stub-video-model"
        let validReq = VideoGenRequest(
            model: model,
            prompt: "waves crashing on rocks",
            seed: 42,
            width: 768,
            height: 512,
            numFrames: 25,
            fps: 24,
            mode: .oneStage,
            steps: 8,
            cfgScale: 3.0,
            stgScale: 1.0,
            keepResident: true
        )
        var emptyReq = validReq
        emptyReq.prompt = ""

        // Single run: invalid call while in-flight must NOT clobber lastTarget.
        lock.withLock { delayFirstCall = true }
        service.generate(validReq, server: server)
        service.generate(emptyReq, server: server)

        let singleOOM = await waitUntil {
            if case .failed(let n) = service.phase, n.canUnloadAndRetry { return true }
            return false
        }
        XCTAssertTrue(singleOOM)
        service.unloadOtherModelsAndRetry(server: server)
        let singleRetried = await waitUntil {
            if case .failed(let n) = service.phase, n.rawMessage.contains("video-retry-reached") { return true }
            return false
        }
        XCTAssertTrue(singleRetried)
        XCTAssertEqual(unloadBodies.count, 1)
        XCTAssertEqual(unloadBodies.first?["if_idle"] as? Bool, true)
        XCTAssertEqual(videoRequests.count, 2)
        XCTAssertEqual(videoRequests[1]["prompt"] as? String, "waves crashing on rocks")
        XCTAssertEqual(videoRequests[1]["seed"] as? Int, 42)

        // Storyboard run: invalid storyboard call while in-flight must NOT clobber lastTarget, and retry replays storyboard.
        lock.withLock {
            videoRequests.removeAll()
            unloadBodies.removeAll()
            delayFirstCall = true
        }

        let shots: [(prompt: String, frames: Int, endFrame: String?, machine: String?)] = [
            ("Shot one sunrise", 25, nil, nil),
            ("Shot two sunset", 33, nil, nil),
        ]
        service.generateStoryboard(validReq, shots: shots, peers: [], server: server)
        service.generateStoryboard(validReq, shots: [("", 25, nil, nil)], peers: [], server: server)

        let boardOOM = await waitUntil {
            if case .failed(let n) = service.phase, n.canUnloadAndRetry { return true }
            return false
        }
        XCTAssertTrue(boardOOM)
        service.unloadOtherModelsAndRetry(server: server)
        let boardRetried = await waitUntil {
            if case .failed(let n) = service.phase, n.rawMessage.contains("video-retry-reached") { return true }
            return false
        }
        XCTAssertTrue(boardRetried)
        XCTAssertEqual(unloadBodies.count, 1)
        XCTAssertEqual(videoRequests.count, 2)
        XCTAssertEqual(videoRequests[1]["prompt"] as? String, "Shot one sunrise")
    }

    @MainActor
    func testRenderAcrossTracksWhichDeviceProducedTheFinalOOM() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("render-across-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let joinPNG = tmpDir.appendingPathComponent("join.png")
        try writeTinyPNG(to: joinPNG)

        let lock = NSLock()
        var remoteFailsWithOOM = true

        let stub = try StubHTTPServer { req in
            switch req.path {
            case "/v1/load-model":
                return .json(["model": ["id": "local-h3", "loaded": true, "meta": ["architecture": "minimax_h3"]]])
            case "/v1/models":
                return .json(["data": [
                    ["id": "chat-a", "loaded": true, "bytes_resident": 17_000_000_000, "capabilities": ["chat"], "meta": [:]],
                ]])
            case "/metrics.json":
                return .json(["gauges": ["requests_running": 0, "requests_waiting": 0, "requests_prefilling": 0], "sessions": []])
            case "/v1/video/generations":
                let model = req.jsonBody?["model"] as? String ?? ""
                lock.lock()
                let remoteOOM = remoteFailsWithOOM
                lock.unlock()
                let isRemoteCall = model == "h3@studio"
                if remoteOOM {
                    // Local device 0 drops out immediately on a non-memory error; remote peer then OOMs.
                    if !isRemoteCall {
                        return .text(500, "local transient decode error")
                    }
                    Thread.sleep(forTimeInterval: 0.08)
                    return .text(400, "1280x720 x 124 frames needs ~25.0 GB but 12.5 GB is available")
                } else {
                    // Remote peer drops out immediately on a non-memory error; local device 0 then OOMs.
                    if isRemoteCall {
                        return .text(500, "remote peer disconnected")
                    }
                    Thread.sleep(forTimeInterval: 0.08)
                    return .text(400, "1280x720 x 124 frames needs ~25.0 GB but 12.5 GB is available")
                }
            default:
                return .json([:])
            }
        }
        defer { stub.stop() }

        let server = ServerManager()
        server.status = .running
        server.port = stub.port
        server.resolveModelDir = { _ in "/tmp/local-h3" }

        let service = VideoGenService()
        service.outputPathMaker = { _ in tmpDir.appendingPathComponent("clip-\(UUID().uuidString).mp4").path }

        var model = VideoModelPreset.all.first!
        model.repo = "test-org/local-h3"
        let base = VideoGenRequest(
            model: model,
            prompt: "storyboard",
            seed: 1,
            width: 768,
            height: 512,
            numFrames: 25,
            fps: 24,
            mode: .oneStage,
            steps: 8,
            cfgScale: 3.0,
            stgScale: 1.0,
            keepResident: true
        )
        let shots: [(prompt: String, frames: Int, endFrame: String?, machine: String?)] = [
            ("Shot 1", 25, joinPNG.path, nil),
            ("Shot 2", 25, nil, nil),
        ]
        let peers = [RenderDevice(modelId: "h3@studio", peer: "studio")]

        // Case 1: local fails first (non-memory), remote fails last (OOM) -> must NOT offer local unload.
        service.generateStoryboard(base, shots: shots, peers: peers, server: server)
        let case1Done = await waitUntil {
            if case .failed = service.phase { return true }
            return false
        }
        XCTAssertTrue(case1Done)
        guard case .failed(let remoteNotice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(remoteNotice.isMemoryFailure)
        XCTAssertFalse(remoteNotice.canUnloadAndRetry, "remote peer OOM must not offer local model unload")
        XCTAssertTrue(remoteNotice.otherModels.isEmpty)

        // Case 2: remote fails first (non-memory), local fails last (OOM) -> SHOULD offer local unload.
        lock.withLock { remoteFailsWithOOM = false }
        service.generateStoryboard(base, shots: shots, peers: peers, server: server)
        let case2Done = await waitUntil {
            if case .failed = service.phase { return true }
            return false
        }
        XCTAssertTrue(case2Done)
        guard case .failed(let localNotice) = service.phase else { return XCTFail("expected .failed") }
        XCTAssertTrue(localNotice.isMemoryFailure)
        XCTAssertTrue(localNotice.canUnloadAndRetry, "local OOM after remote dropout should offer local unload")
        XCTAssertEqual(localNotice.otherModelIds, ["chat-a"])
    }

    // MARK: - Localization

    func testLocalizationEntriesExistInChineseAndKoreanCatalogs() throws {
        let resources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/MLXServe/Resources")
        let keys = [
            "Not enough memory",
            "Unload other models and retry",
            "Unloading other models…",
            "Not enough memory to start generation because %@ is currently loaded in memory. Unload it to free memory and retry.",
            "Not enough memory to start generation because other models (%@) are currently loaded in memory. Unload them to free memory and retry.",
            "Not enough memory to start generation because %@ is currently serving a request. Wait for it to finish, then unload it and retry.",
            "Not enough memory to start generation because other models (%@) are currently serving requests. Wait for them to finish, then unload them and retry.",
            "Skipped unloading %@ because it is currently serving a request. Wait for it to finish and retry.",
            "Skipped unloading %@ because they are currently serving requests. Wait for them to finish and retry.",
            "Couldn't verify whether other models are currently serving requests. Unload them manually from the menu bar and retry.",
            "%@ is currently serving a request and will not be unloaded.",
            "%@ are currently serving requests and will not be unloaded.",
            "Couldn't unload %@.",
            "Couldn't unload %@: %@",
        ]
        for lproj in ["zh-Hans.lproj", "ko.lproj"] {
            let bundle = try XCTUnwrap(Bundle(url: resources.appendingPathComponent(lproj)))
            for key in keys {
                XCTAssertNotEqual(bundle.localizedString(forKey: key, value: nil, table: nil), key,
                                  "\(lproj) missing translation for: \(key)")
            }
        }
    }
}
